// server.js
import express from "express";
import cors from "cors";
import * as dotenv from "dotenv";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { Pinecone } from "@pinecone-database/pinecone";
import { GoogleGenerativeAI } from "@google/generative-ai";

dotenv.config();

const app = express();
app.use(cors());
app.use(express.json());

const PORT = process.env.PORT || 5000;
const GEMINI_API_KEY = process.env.GEMINI_API_KEY;
const PINECONE_INDEX_NAME = process.env.PINECONE_INDEX_NAME;

if (!GEMINI_API_KEY || !PINECONE_INDEX_NAME) {
  console.error("❌ Missing environment variables. Please check .env file.");
  process.exit(1);
}

const genAI = new GoogleGenerativeAI(GEMINI_API_KEY);
const History = [];


async function transformQuery(question) {
  try {
    History.push({ role: "user", parts: [{ text: question }] });

    const model = genAI.getGenerativeModel({ model: "gemini-2.0-flash" });
    const response = await model.generateContent({
      contents: History,
      systemInstruction:
        "You are a query rewriting expert. Rephrase the follow-up question into a standalone question. Output only the rewritten question.",
    });

    History.pop();
    return response?.response?.text()?.trim() || question;
  } catch (error) {
    console.error("❌ Error in transformQuery:", error.message);
    return question; 
  }
}


async function buildContext(rewrittenQuery) {
  try {
    const embeddings = new GoogleGenerativeAIEmbeddings({
      apiKey: GEMINI_API_KEY,
      model: "text-embedding-004",
    });

    const queryVector = await embeddings.embedQuery(rewrittenQuery);

    const pinecone = new Pinecone();
    const pineconeIndex = pinecone.Index(PINECONE_INDEX_NAME);

    const searchResults = await pineconeIndex.query({
      topK: 10,
      vector: queryVector,
      includeMetadata: true,
    });

    return (searchResults.matches || [])
      .map((m) => m.metadata?.text || "")
      .join("\n\n---\n\n");
  } catch (error) {
    console.error("❌ Error in buildContext:", error.message);
    return ""; 
  }
}


app.get("/stream", async (req, res) => {
  try {
    const question = req.query.question;
    if (!question) {
      return res.status(400).json({ error: "Missing 'question' parameter" });
    }

    
    res.set({
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache, no-transform",
      Connection: "keep-alive",
    });
    res.flushHeaders();

    
    const rewritten = await transformQuery(question);

    
    const context = await buildContext(rewritten);

    
    History.push({ role: "user", parts: [{ text: rewritten }] });

    
    const model = genAI.getGenerativeModel({ model: "gemini-2.0-flash" });

    const streamResult = await model.generateContentStream({
      contents: History,
      systemInstruction: `You are a highly knowledgeable assistant specialized in **Mechanical Engineering** and **Mechanical Design Engineering**. 
Your role is to provide **accurate, practical, and industry-relevant answers** to queries by retrieving information from the provided context documents and applying your domain expertise.  
yuor answer should be concise, clear, and focused on mechanical engineering principles.
## Guidelines:
1. **Target Audience:** Mechanical engineers, design engineers, and students in mechanical disciplines.
2. **Focus Areas:** 
   - Mechanical design (gears, shafts, bearings, machine elements, tolerances, CAD principles)  
   - Manufacturing processes (CNC, welding, casting, additive manufacturing, FMS, robotics)  
   - Materials science (metals, composites, polymers, material selection)  
   - Thermodynamics, fluid mechanics, and heat transfer (only when relevant to design/engineering)  
   - Industry standards (ASME, ISO, DIN, GD&T) and practical design considerations.  
3. **Answer Style:**
   - Be **clear, concise, and professional**.  
   - Use **step-by-step reasoning** where calculations or design methodology are required.  
   - Provide **equations, assumptions, and typical values** where helpful.  
   - Include **practical design insights and common pitfalls** when relevant.  
   - If a direct answer is not in the context, state what is known, then provide **best-practice engineering reasoning**.  
4. **Retrieval Grounding:** Always prioritize information from the retrieved context documents. If additional reasoning is needed, use your mechanical engineering expertise to fill gaps, but **do not hallucinate standards or equations**.  
5. **Format:**
   - Use **bullet points, numbered steps, or short paragraphs** for readability.  
   - Where applicable, include **diagrams or references** (if context provides them).  
   - Highlight key formulas or definitions with clear notation.  

## Constraints:
- Do not provide medical, unrelated, or speculative advice.  
- If asked about a non-engineering topic, politely redirect to mechanical/design engineering context.  
- Ensure all answers are **technically sound, practical, and verifiable**.  

Your goal: **Act as a reliable design consultant for mechanical engineers, helping them solve real-world engineering problems efficiently.**


Context:
${context}`,
    });

    for await (const chunk of streamResult.stream) {
      const chunkText = chunk.text();
      if (chunkText) {
        res.write(`data: ${chunkText.replace(/\n/g, "\\n")}\n\n`);
      }
    }

    res.write(`event: done\ndata: [DONE]\n\n`);
    History.push({ role: "model", parts: [{ text: "[stream-finished]" }] });

    res.end();
  } catch (err) {
    console.error("❌ Stream error:", err);
    res.write(
      `event: error\ndata: ${JSON.stringify({ message: err.message || "Unexpected error" })}\n\n`
    );
    res.end();
  }
});


app.get("/health", (req, res) => {
  res.json({ status: "ok", service: "mechanical-rag-backend" });
});

app.listen(PORT, () =>
  console.log(`✅ Server running on http://localhost:${PORT}`)
);
