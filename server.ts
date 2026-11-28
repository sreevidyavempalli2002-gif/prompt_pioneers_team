import 'dotenv/config';
import crypto from 'crypto';
import express from 'express';
import type { NextFunction, Request, Response } from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { buildPatientRecord } from './src/lib/riskModel.ts';
import type { StaffProfile, StaffRole } from './src/types/auth.ts';
import type {
  PatientClinicalInput,
  PatientRecord,
  SupportedLanguage,
} from './src/types/clinical.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const SESSION_SECRET =
  process.env.SESSION_SECRET?.trim() || crypto.randomBytes(32).toString('hex');
const SESSION_TTL_MS = 8 * 60 * 60 * 1000; // 8 hours
const VALID_ROLES = new Set<StaffRole>([
  'Physician / Doctor',
  'Care Coordinator',
  'Discharge Nurse',
  'Department Admin',
]);

interface StoredStaffAccount {
  staffIdNormalized: string;
  staffId: string;
  name: string;
  role: StaffRole;
  department: string;
  salt: string;
  hash: string;
}

interface ActiveSession {
  jti: string;
  staff: StaffProfile;
  exp: number;
}

interface AuthedRequest extends Request {
  staff?: StaffProfile;
  sessionJti?: string;
}

const staffAccounts = new Map<string, StoredStaffAccount>();
const activeSessions = new Map<string, ActiveSession>();
const loginAttempts = new Map<string, { count: number; resetAt: number }>();
const registerAttempts = new Map<string, { count: number; resetAt: number }>();

const DUMMY_SALT = crypto.randomBytes(16).toString('hex');
const DUMMY_HASH = crypto.scryptSync('carebridge-dummy-verification', DUMMY_SALT, 64).toString('hex');

function getConfiguredEnvPasscode(): string {
  return (process.env.STAFF_LOGIN_PASSCODE || '').trim();
}

function hashPassword(password: string): { salt: string; hash: string } {
  const salt = crypto.randomBytes(16).toString('hex');
  const hash = crypto.scryptSync(password, salt, 64).toString('hex');
  return { salt, hash };
}

function verifyScryptPassword(password: string, salt: string, storedHash: string): boolean {
  const derived = crypto.scryptSync(password, salt, 64);
  const storedBuf = Buffer.from(storedHash, 'hex');
  if (derived.length !== storedBuf.length) return false;
  return crypto.timingSafeEqual(derived, storedBuf);
}

function verifyEnvPasscode(input: string, envPasscode: string): boolean {
  const a = crypto.createHash('sha256').update(input, 'utf8').digest();
  const b = crypto.createHash('sha256').update(envPasscode, 'utf8').digest();
  return crypto.timingSafeEqual(a, b);
}

function signTokenPayload(payloadB64: string): string {
  return crypto
    .createHmac('sha256', SESSION_SECRET)
    .update(payloadB64)
    .digest('base64url');
}

function createStaffSession(staff: StaffProfile): string {
  const jti = crypto.randomBytes(18).toString('base64url');
  const exp = Date.now() + SESSION_TTL_MS;
  activeSessions.set(jti, { jti, staff, exp });
  const payloadB64 = Buffer.from(JSON.stringify({ jti, exp }), 'utf8').toString('base64url');
  const signature = signTokenPayload(payloadB64);
  return `${payloadB64}.${signature}`;
}

function extractBearerToken(req: Request): string | null {
  const authHeader = req.headers.authorization;
  if (!authHeader || typeof authHeader !== 'string') return null;
  if (!authHeader.startsWith('Bearer ')) return null;
  return authHeader.slice(7).trim() || null;
}

function verifyStaffToken(token: string): ActiveSession | null {
  const parts = token.split('.');
  if (parts.length !== 2) return null;
  const [payloadB64, providedSig] = parts;
  const expectedSig = signTokenPayload(payloadB64);
  const providedBuf = Buffer.from(providedSig, 'utf8');
  const expectedBuf = Buffer.from(expectedSig, 'utf8');
  if (providedBuf.length !== expectedBuf.length) return null;
  if (!crypto.timingSafeEqual(providedBuf, expectedBuf)) return null;

  try {
    const parsed = JSON.parse(Buffer.from(payloadB64, 'base64url').toString('utf8')) as {
      jti?: string;
      exp?: number;
    };
    if (!parsed.jti || typeof parsed.exp !== 'number') return null;
    if (Date.now() > parsed.exp) {
      activeSessions.delete(parsed.jti);
      return null;
    }
    const session = activeSessions.get(parsed.jti);
    if (!session || Date.now() > session.exp) {
      activeSessions.delete(parsed.jti);
      return null;
    }
    return session;
  } catch {
    return null;
  }
}

function requireStaffAuth(req: AuthedRequest, res: Response, next: NextFunction) {
  const token = extractBearerToken(req);
  if (!token) {
    return res.status(401).json({ error: 'Hospital staff login required.' });
  }
  const session = verifyStaffToken(token);
  if (!session) {
    return res.status(401).json({ error: 'Session expired or invalid. Please sign in again.' });
  }
  req.staff = session.staff;
  req.sessionJti = session.jti;
  next();
}

function sanitizeRole(role: unknown): StaffRole {
  return typeof role === 'string' && VALID_ROLES.has(role as StaffRole)
    ? (role as StaffRole)
    : 'Physician / Doctor';
}

function checkRateLimit(
  store: Map<string, { count: number; resetAt: number }>,
  ip: string,
  maxAttempts: number
): boolean {
  const now = Date.now();
  const entry = store.get(ip);
  if (!entry || now > entry.resetAt) return true;
  return entry.count < maxAttempts;
}

function recordAttempt(
  store: Map<string, { count: number; resetAt: number }>,
  ip: string,
  windowMs: number
) {
  const now = Date.now();
  const entry = store.get(ip);
  if (!entry || now > entry.resetAt) {
    store.set(ip, { count: 1, resetAt: now + windowMs });
  } else {
    entry.count += 1;
  }
}

function getGenAIClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error(
      'GEMINI_API_KEY is not configured. Please check your API key in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  // 0. Hospital Staff Authentication Routes (Multi-Staff Sign In + Create Account)
  app.get('/api/auth/status', (_req, res) => {
    const envPasscode = getConfiguredEnvPasscode();
    return res.json({
      hasRegisteredAccounts: staffAccounts.size > 0,
      usesEnvPasscode: Boolean(envPasscode),
    });
  });

  app.post('/api/auth/register', (req, res) => {
    const clientIp = req.ip || 'unknown';
    if (!checkRateLimit(registerAttempts, clientIp, 15)) {
      return res
        .status(429)
        .json({ error: 'Too many account creation attempts. Please try again shortly.' });
    }

    const { staffId, name, role, department, password, hospitalPasscode } = req.body as {
      staffId?: unknown;
      name?: unknown;
      role?: unknown;
      department?: unknown;
      password?: unknown;
      hospitalPasscode?: unknown;
    };

    if (
      typeof staffId !== 'string' ||
      typeof name !== 'string' ||
      typeof password !== 'string'
    ) {
      return res.status(400).json({ error: 'Please provide Staff ID, full name, and password.' });
    }

    const cleanId = staffId.trim().slice(0, 80);
    const cleanName = name.trim().slice(0, 100);
    const cleanDept =
      typeof department === 'string' && department.trim()
        ? department.trim().slice(0, 60)
        : 'Internal Medicine';

    if (!cleanId || !cleanName) {
      return res.status(400).json({ error: 'Staff ID and full name are required.' });
    }
    if (password.length < 8 || password.length > 128) {
      return res
        .status(400)
        .json({ error: 'Password must be between 8 and 128 characters.' });
    }

    const envPasscode = getConfiguredEnvPasscode();
    if (envPasscode) {
      if (
        typeof hospitalPasscode !== 'string' ||
        !hospitalPasscode ||
        !verifyEnvPasscode(hospitalPasscode, envPasscode)
      ) {
        recordAttempt(registerAttempts, clientIp, 10 * 60 * 1000);
        return res
          .status(403)
          .json({ error: 'Invalid hospital access passcode. Please check with hospital admin.' });
      }
    }

    const normalizedId = cleanId.toLowerCase();
    if (staffAccounts.has(normalizedId)) {
      return res.status(409).json({
        error: 'An account with this Staff ID or email already exists. Switch to Sign In.',
      });
    }

    recordAttempt(registerAttempts, clientIp, 10 * 60 * 1000);
    const { salt, hash } = hashPassword(password);
    const cleanRole = sanitizeRole(role);

    staffAccounts.set(normalizedId, {
      staffIdNormalized: normalizedId,
      staffId: cleanId,
      name: cleanName,
      role: cleanRole,
      department: cleanDept,
      salt,
      hash,
    });

    const staff: StaffProfile = {
      staffId: cleanId,
      name: cleanName,
      role: cleanRole,
      department: cleanDept,
      signedInAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
    };

    const token = createStaffSession(staff);
    return res.status(201).json({ token, staff });
  });

  app.post('/api/auth/login', (req, res) => {
    const clientIp = req.ip || 'unknown';
    if (!checkRateLimit(loginAttempts, clientIp, 10)) {
      return res
        .status(429)
        .json({ error: 'Too many failed login attempts. Please try again in a few minutes.' });
    }

    const { staffId, password, name, role, department } = req.body as {
      staffId?: unknown;
      password?: unknown;
      name?: unknown;
      role?: unknown;
      department?: unknown;
    };

    if (typeof staffId !== 'string' || typeof password !== 'string') {
      return res.status(400).json({ error: 'Staff ID and password are required.' });
    }

    const cleanId = staffId.trim().slice(0, 80);
    if (!cleanId || !password || password.length > 128) {
      return res.status(400).json({ error: 'Staff ID and password are required.' });
    }

    const normalizedId = cleanId.toLowerCase();
    const account = staffAccounts.get(normalizedId);

    if (account) {
      const passwordValid = verifyScryptPassword(password, account.salt, account.hash);
      if (!passwordValid) {
        recordAttempt(loginAttempts, clientIp, 5 * 60 * 1000);
        return res.status(401).json({ error: 'Invalid staff ID or password.' });
      }

      loginAttempts.delete(clientIp);
      const staff: StaffProfile = {
        staffId: account.staffId,
        name: account.name,
        role: account.role,
        department: account.department,
        signedInAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };

      const token = createStaffSession(staff);
      return res.json({ token, staff });
    }

    const envPasscode = getConfiguredEnvPasscode();
    if (envPasscode && verifyEnvPasscode(password, envPasscode)) {
      loginAttempts.delete(clientIp);
      const staff: StaffProfile = {
        staffId: cleanId,
        name:
          typeof name === 'string' && name.trim()
            ? name.trim().slice(0, 100)
            : cleanId,
        role: sanitizeRole(role),
        department:
          typeof department === 'string' && department.trim()
            ? department.trim().slice(0, 60)
            : 'Internal Medicine',
        signedInAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
      };
      const token = createStaffSession(staff);
      return res.json({ token, staff });
    }

    // Constant-time verification even when Staff ID does not exist
    verifyScryptPassword(password, DUMMY_SALT, DUMMY_HASH);
    recordAttempt(loginAttempts, clientIp, 5 * 60 * 1000);
    return res.status(401).json({ error: 'Invalid staff ID or password.' });
  });

  app.get('/api/auth/me', requireStaffAuth, (req: AuthedRequest, res) => {
    return res.json({ staff: req.staff });
  });

  app.post('/api/auth/logout', (req, res) => {
    const token = extractBearerToken(req);
    if (token) {
      const session = verifyStaffToken(token);
      if (session) {
        activeSessions.delete(session.jti);
      }
    }
    return res.json({ ok: true });
  });

  // 1. ML Readmission Risk Scoring API (single or batch, protected)
  app.post('/api/score', requireStaffAuth, (req, res) => {
    try {
      const payload = req.body;
      if (Array.isArray(payload?.patients)) {
        const records = payload.patients.map((p: PatientClinicalInput) =>
          buildPatientRecord(p)
        );
        return res.json({ records });
      }
      if (!payload?.patient) {
        return res.status(400).json({ error: 'Missing patient data in request body.' });
      }
      const record = buildPatientRecord(payload.patient as PatientClinicalInput);
      return res.json({ record });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to score patient record.';
      return res.status(400).json({ error: message });
    }
  });

  // 2. Gemini AI Plain-Language Discharge Summary + Regional Language Translation (protected)
  app.post('/api/ai/discharge-summary', requireStaffAuth, async (req, res) => {
    try {
      const { patient, language } = req.body as {
        patient?: PatientRecord;
        language?: SupportedLanguage;
      };

      if (!patient || !patient.name) {
        return res.status(400).json({ error: 'Missing patient details.' });
      }

      const targetLanguage: SupportedLanguage = language || patient.preferredLanguage || 'English';
      const ai = getGenAIClient();

      const approvedInterventions = patient.interventions
        .filter((i) => i.approved)
        .map((i) => `${i.title} (${i.timeframe})`)
        .join('; ');

      const topDrivers = patient.drivers
        .filter((d) => d.direction === 'increases')
        .slice(0, 3)
        .map((d) => `${d.label}: ${d.observedValue}`)
        .join('; ');

      const prompt = `Create a warm, clear, plain-language hospital discharge summary and home-care instruction sheet for this patient.
Write ALL output text strictly in ${targetLanguage} (using natural, everyday ${targetLanguage} at a 6th-grade reading level that a patient and family caregiver can easily follow).

Patient Information:
- Name: ${patient.name} (Age ${patient.age})
${patient.weightKg != null ? `- Weight: ${patient.weightKg} kg\n` : ''}${patient.bloodPressure ? `- Blood Pressure: ${patient.bloodPressure}\n` : ''}- Hospital Department: ${patient.department}
- Main Health Condition: ${patient.primaryDiagnosis}
- Current Health Status: ${patient.healthSeverity}
- Days Stayed in Hospital: ${patient.timeInHospital} days
- Past Hospital Visits (Last Year): ${patient.numberInpatient}
- Daily Medicines: ${patient.dailyMedications.map((m) => `${m.name} (${m.doseLabel}, ${m.slots.join(' & ')}, ${m.mealTiming})`).join('; ') || patient.medications.join('; ') || 'As prescribed'}
- Key Risk Factors: ${topDrivers || 'General home recovery'}
- Next Department Appointment: ${patient.appointment.department} on ${patient.appointment.date} at ${patient.appointment.timeSlot} with ${patient.appointment.doctorName}
- Scheduled Plan: ${approvedInterventions || 'Follow-up clinic check'}

Requirements:
- Keep sentences short, reassuring, and free of medical jargon.
- Clearly explain how to take the discharge medications safely.
- List specific red-flag warning signs that mean the patient should call the care team or return to the hospital immediately.
- Include a concise automated SMS/WhatsApp follow-up reminder message (under 240 characters) in ${targetLanguage} from CareBridge Hospital Care Team.`;

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: prompt,
        config: {
          systemInstruction:
            'You are a clinical discharge educator who writes accurate, compassionate, plain-language hospital discharge instructions for patients and caregivers. Never invent medications not provided in the chart.',
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              summaryTitle: {
                type: Type.STRING,
                description: 'Short patient-friendly title for the discharge sheet in the requested language.',
              },
              plainLanguageOverview: {
                type: Type.STRING,
                description: '2-3 simple sentences explaining why they were in the hospital and what to focus on at home.',
              },
              medicationGuide: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: 'Clear bullet instructions for taking their listed medications safely.',
              },
              warningSigns: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: '4-5 specific warning signs requiring an immediate call to the care team or ER visit.',
              },
              followUpChecklist: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
                description: '3-4 concrete post-discharge follow-up steps with timing.',
              },
              reminderSms: {
                type: Type.STRING,
                description: 'A friendly automated SMS/WhatsApp follow-up reminder message under 240 characters in the target language.',
              },
            },
            required: [
              'summaryTitle',
              'plainLanguageOverview',
              'medicationGuide',
              'warningSigns',
              'followUpChecklist',
              'reminderSms',
            ],
          },
        },
      });

      const rawText = (response.text ?? '{}').trim();
      const parsed = JSON.parse(rawText);

      return res.json({
        dischargeSummary: {
          language: targetLanguage,
          ...parsed,
          generatedAt: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      });
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : 'Unable to generate discharge summary via Gemini API.';
      const status =
        message.includes('API_KEY_INVALID') || message.includes('PERMISSION_DENIED')
          ? 403
          : message.includes('RESOURCE_EXHAUSTED')
            ? 429
            : 500;
      return res.status(status).json({ error: message });
    }
  });

  // 3. Gemini AI Automated Follow-up Reminder Composer (protected)
  app.post('/api/ai/reminder-message', requireStaffAuth, async (req, res) => {
    try {
      const { patientName, channel, dueDate, description, language } = req.body as {
        patientName?: string;
        channel?: string;
        dueDate?: string;
        description?: string;
        language?: SupportedLanguage;
      };

      if (!patientName || !description) {
        return res.status(400).json({ error: 'Missing follow-up task details.' });
      }

      const ai = getGenAIClient();
      const targetLang = language || 'English';

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: `Write a short, friendly hospital post-discharge follow-up SMS/WhatsApp reminder in ${targetLang} (max 220 characters) for patient ${patientName}.
Appointment type: ${channel || 'Care Coordinator Check-in'} on ${dueDate || 'upcoming date'}.
Purpose: ${description}.
Include a polite prompt to reply YES to confirm or CALL for help.`,
        config: {
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
        },
      });

      return res.json({
        message: (response.text ?? '').trim(),
      });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Unable to generate reminder message.';
      return res.status(500).json({ error: message });
    }
  });

  // 4. Gemini AI Department Appointment SMS + Spoken Low-Literacy Daily Tablet Reminder (protected)
  app.post('/api/ai/patient-alerts', requireStaffAuth, async (req, res) => {
    try {
      const { type, patientName, language, appointment, dailyMedications } = req.body as {
        type: 'appointment' | 'daily_meds';
        patientName: string;
        language?: SupportedLanguage;
        appointment?: {
          department: string;
          doctorName: string;
          date: string;
          timeSlot: string;
          clinicRoom: string;
          visitType: string;
          urgency: string;
        };
        dailyMedications?: Array<{
          name: string;
          doseLabel: string;
          mealTiming: string;
          slots: string[];
          simplePurpose: string;
        }>;
      };

      if (!patientName || !type) {
        return res.status(400).json({ error: 'Missing alert parameters.' });
      }

      const ai = getGenAIClient();
      const targetLang = language || 'English';

      const prompt =
        type === 'appointment'
          ? `Write two outputs strictly in very simple, warm, everyday ${targetLang} suitable for an elderly or low-literacy patient:
1) "smsText": A clear hospital appointment confirmation SMS/WhatsApp message (under 280 characters) telling ${patientName} that the ${appointment?.department} department booked their ${appointment?.visitType} appointment with ${appointment?.doctorName} on ${appointment?.date} at ${appointment?.timeSlot} (${appointment?.clinicRoom}).
2) "voiceScript": A gentle, slow, easy-to-understand 2-3 sentence spoken phone voice message in ${targetLang} greeting ${patientName} and repeating the day, time, doctor, and department clearly.`
          : `Write two outputs strictly in very simple, warm, everyday ${targetLang} suitable for an uneducated or low-literacy patient who needs help remembering which tablets to take and when:
Patient: ${patientName}
Daily Medicines:
${(dailyMedications || [])
  .map(
    (m) =>
      `- ${m.name} (${m.doseLabel}): take at ${m.slots.join(' & ')}, ${m.mealTiming} (${m.simplePurpose})`
  )
  .join('\n')}

1) "smsText": A super-simple daily WhatsApp/SMS reminder grouped by Morning, Afternoon, Evening, Night (under 320 characters).
2) "voiceScript": A warm, clear spoken daily voice reminder script (3-4 short sentences) in ${targetLang} telling the patient step-by-step which medicine to take in the morning, afternoon, evening, and night, and whether before or after food.`;

      const response = await ai.models.generateContent({
        model: 'gemini-4-hydrogen',
        contents: prompt,
        config: {
          systemInstruction:
            'You are a compassionate hospital care coordinator helping low-literacy patients understand their clinic appointments and daily tablet schedules. Use ultra-simple words and zero medical jargon.',
          thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              smsText: { type: Type.STRING },
              voiceScript: { type: Type.STRING },
            },
            required: ['smsText', 'voiceScript'],
          },
        },
      });

      const parsed = JSON.parse((response.text ?? '{}').trim());
      return res.json(parsed);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Unable to generate patient phone alert.';
      return res.status(500).json({ error: message });
    }
  });

  // Mount Vite dev server in development or static dist in production
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  const PORT = Number(process.env.PORT) || 3000;
  app.listen(PORT, '0.0.0.0', () => {
    console.log(`CareBridge Clinical server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
