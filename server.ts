/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import express from 'express';
import path from 'path';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, Type } from '@google/genai';
import dotenv from 'dotenv';
import { EXAMS_DATA } from './src/data/exams';

dotenv.config();

const app = express();
const PORT = 3000;

app.use(express.json());

// Initialize GoogleGenAI client lazily to avoid crash if API key is not yet present
let aiInstance: GoogleGenAI | null = null;
function getAI(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is required but not configured. Set it in Settings > Secrets.');
  }
  if (!aiInstance) {
    aiInstance = new GoogleGenAI({
      apiKey: apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        }
      }
    });
  }
  return aiInstance;
}

// REST Endpoint: 1. Health/Ping check
app.get('/api/health', (req, res) => {
  res.json({
    status: 'ok',
    timestamp: new Date().toISOString(),
    apiKeysLoaded: !!process.env.GEMINI_API_KEY
  });
});

// Helper: Format exams list into brief text for grounding system instructions
function getExamsContext(): string {
  return EXAMS_DATA.map(ex => (
    `- ID: ${ex.id}\n  Name: ${ex.name}\n  Body: ${ex.conductingBody}\n  Region: ${ex.region}${ex.state ? ` (${ex.state})` : ''}\n  Type: ${ex.examType}\n  Age Limit: ${ex.minAge} to ${ex.maxAge}\n  Required Education: ${ex.requiredLevel}\n  Required Streams: ${ex.requiredStreams.join(', ')}\n  Fees info: Standard: Rs.${ex.fee.standard}, Women: Rs.${ex.fee.women}, SC/ST/PwD: Rs.${ex.fee.scStPwD}\n  Benefits for Women/Gender Info: ${ex.womenReservationsDetails}\n  Physical criteria (if any): ${ex.physicalStandardsRequired || 'None'}\n  Description: ${ex.description}`
  )).join('\n\n');
}

// REST Endpoint: 2. Career Advisor AI Chat
app.post('/api/chat', async (req, res) => {
  try {
    const { messages, userProfile } = req.body;

    if (!messages || !Array.isArray(messages)) {
      return res.status(400).json({ error: "Invalid messages format. Must be an array." });
    }

    // Prepare profile preamble
    let profileContext = "User has not submitted a profile yet.";
    if (userProfile) {
      profileContext = `
Active User Profile:
- Age: ${userProfile.age}
- Gender: ${userProfile.gender}
- Education Level: ${userProfile.educationLevel}
- Specific Major/Subject: ${userProfile.stream}
- Location: ${userProfile.state}, ${userProfile.country}
- Indian Citizenship: ${userProfile.isIndianCitizen ? 'Yes' : 'No'}
`;
    }

    let inlineAi: GoogleGenAI;
    try {
      inlineAi = getAI();
    } catch {
      // Return a simulated high-quality help text if no API key is specified rather than breaking
      const mockReply = `
[DEMO MODE - GEMINI KEY NOT DEFINED] 

I am your Career Eligibility Compass. To activate full interactive AI counseling powered by Gemini, please add a \`GEMINI_API_KEY\` inside the **Secrets panel in AI Studio's settings**.

${userProfile ? `Looking at your details (${userProfile.educationLevel} in ${userProfile.stream}, ${userProfile.state}):
- For national level: Consider UPSC CSE (Completely FREE for female applicants!).
- For state level in West Bengal: Look at WBPSC Clerkship or WBCS if you seek administration.
- For Global: IELTS or TEFL teaching certification is outstanding if your stream involves English!` : "Please fill out your educational profile above, and I can list matching exams for you!"}
`;
      return res.json({ response: mockReply.trim() });
    }

    // Map client chat history to contents format of generateContent
    const examGrounding = getExamsContext();
    const systemInstruction = `
You are the official "Exam Eligibility Platform AI Career Advisor". Your role is to guide the user on which competitive exams, higher-study entrances, and official international opportunities they qualify for. 

You must integrate both the local/national/global structured exams below AND general career guidance.

${profileContext}

Available Structured Exams Matrix:
${examGrounding}

RULES:
1. Always keep the conversation supportive, encouraging, and clear.
2. If the user fits specific criteria (e.g., female), highlight any gender advantages (e.g., UPSC and SSC have Rs.0 fees, special reservations WB Lady Police SI, OTA CDS slots).
3. Ground your knowledge in the preloaded exams above first, but feel free to suggest general categories like TEFL, UN YPP, or other matches.
4. Keep answers clean, readable (using lists and tables where appropriate), and split complex points with bold text headers.
`;

    // Map conversation array. Last message is user's message
    const lastMessage = messages[messages.length - 1];
    
    // We can compile history into a message block or use chats.
    const chatPrompt = lastMessage.content;
    
    // To support full chat history context in a simpler generateContent call
    const conversationHistoryText = messages.slice(0, -1).map((m: any) => `${m.role === 'user' ? 'User' : 'Advisor'}: ${m.content}`).join('\n\n');

    const contents = conversationHistoryText
      ? `Conversation History:\n${conversationHistoryText}\n\nUser: ${chatPrompt}`
      : chatPrompt;

    const response = await inlineAi.models.generateContent({
      model: "gemini-3.5-flash",
      contents,
      config: {
        systemInstruction,
        temperature: 0.7,
      }
    });

    res.json({ response: response.text });
  } catch (error: any) {
    console.error("Chat API Error:", error);
    res.status(500).json({ error: error.message || "Unknown error occurred on server." });
  }
});

// REST Endpoint: 3. Profile / Resume Match Analyzer
app.post('/api/resume-match', async (req, res) => {
  try {
    const { userProfile, resumeText } = req.body;

    if (!userProfile) {
      return res.status(400).json({ error: "User profile is required." });
    }

    if (!resumeText || resumeText.trim().length === 0) {
      return res.status(400).json({ error: "Please provide resume content or background details." });
    }

    let inlineAi: GoogleGenAI;
    try {
      inlineAi = getAI();
    } catch {
      // Mock result if key is missing
      const mockReport = {
        overallScore: 82,
        matchedSkills: ["Written English Communication", "Information Analysis", "Local Admin Knowledge"],
        missingQualifications: ["Technical Aptitude (e.g. basic coding/SQL)", "Military Physical Stamina Test verification"],
        tailoredExamsList: [
          {
            examId: "upsc-cse",
            score: 90,
            suitabilityReason: "Outstanding general science or liberal arts profile. Excellent candidate, and fully free for women applicants.",
            gapAnalysis: "Prepare deeply for GS Paper I, dynamic current events, and essay pacing."
          },
          {
            examId: "tefl-cert",
            score: 95,
            suitabilityReason: "Strong fit for language instructing roles. Provides rapid visa routes to Japan, Korea, or European academies.",
            gapAnalysis: "Requires enrolling in an accredited 120-hour TEFL program (online)."
          }
        ],
        strategicRoadmap: [
          "Complete profile credentials to confirm age limits and reservation eligibility.",
          "Enable women-centric exemptions on national exams like UPSC or SSC.",
          "Review mock question sets for General Studies."
        ]
      };
      return res.json({ report: mockReport, demo: true });
    }

    const examGrounding = getExamsContext();
    const systemPrompt = `
You are a career matcher. You must compare the user's Profile details AND their Resume text against our database of 11 loaded exams, and output a structured analysis report in JSON format.

User Profile:
- Age: ${userProfile.age}
- Gender: ${userProfile.gender}
- Education: ${userProfile.educationLevel}
- Specific Stream: ${userProfile.stream}
- State: ${userProfile.state}
- Indian Citizen: ${userProfile.isIndianCitizen ? 'Yes' : 'No'}

User's Resume/Background description:
"""
${resumeText}
"""

Available Exams Database:
${examGrounding}

Assess the comparison. For each exam:
- Check age boundaries.
- Check educational levels.
- Check constraints (e.g. WB police height parameters or CDS military requirements).
- Check if they matches well based on skills found in the resume.

Generate a JSON object matching the following structure:
{
  "overallScore": number (overall readiness percentage 0-100),
  "matchedSkills": string[],
  "missingQualifications": string[],
  "tailoredExamsList": [
    {
      "examId": string (must match an ID from the database),
      "score": number (suitability 0-100),
      "suitabilityReason": string,
      "gapAnalysis": string
    }
  ],
  "strategicRoadmap": string[] (3-5 items of advice)
}

Do not return any explanation or markdown formatting, except the raw JSON string itself.
`;

    const response = await inlineAi.models.generateContent({
      model: "gemini-3.5-flash",
      contents: systemPrompt,
      config: {
        responseMimeType: "application/json",
        responseSchema: {
          type: Type.OBJECT,
          properties: {
            overallScore: { type: Type.INTEGER },
            matchedSkills: { type: Type.ARRAY, items: { type: Type.STRING } },
            missingQualifications: { type: Type.ARRAY, items: { type: Type.STRING } },
            tailoredExamsList: {
              type: Type.ARRAY,
              items: {
                type: Type.OBJECT,
                properties: {
                  examId: { type: Type.STRING },
                  score: { type: Type.INTEGER },
                  suitabilityReason: { type: Type.STRING },
                  gapAnalysis: { type: Type.STRING }
                },
                required: ["examId", "score", "suitabilityReason", "gapAnalysis"]
              }
            },
            strategicRoadmap: { type: Type.ARRAY, items: { type: Type.STRING } }
          },
          required: ["overallScore", "matchedSkills", "missingQualifications", "tailoredExamsList", "strategicRoadmap"]
        }
      }
    });

    const parsedReport = JSON.parse(response.text.trim());
    res.json({ report: parsedReport, demo: false });
  } catch (error: any) {
    console.error("Resume Matcher Error:", error);
    res.status(500).json({ error: error.message || "Resume examination failed." });
  }
});

// Configure Vite integration for dev vs prod as per Full-Stack guidelines
async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Exam Eligibility Platform running on http://localhost:${PORT}`);
  });
}

startServer();
