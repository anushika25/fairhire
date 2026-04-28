import "express-async-errors";
import express from "express";
import cors from "cors";
import morgan from "morgan";
import dotenv from "dotenv";
import mongoose from "mongoose";

import resumesRouter from "./routes/resumes.js";
import jobsRouter from "./routes/jobs.js";
import reportsRouter from "./routes/reports.js";
import { checkHealth } from "./config/mlService.js";

dotenv.config();

const app = express();
const PORT = process.env.PORT || 3001;
const MONGO_URI = process.env.MONGO_URI || "mongodb://localhost:27017/fairhire";

// ── Middleware ──────────────────────────────────────────────────────────────
app.use(cors({ origin: process.env.CLIENT_URL || "http://localhost:3000" }));
app.use(express.json({ limit: "10mb" }));
app.use(morgan("dev"));

// ── Routes ──────────────────────────────────────────────────────────────────
app.use("/api/resumes", resumesRouter);
app.use("/api/jobs", jobsRouter);
app.use("/api/reports", reportsRouter);

// Server health
app.get("/api/health", (_req, res) =>
  res.json({ status: "ok", service: "fairhire-server" })
);

// ML health proxy – frontend calls this to check ML status
app.get("/api/ml-health", async (_req, res) => {
  try {
    const health = await checkHealth();
    res.json({ status: "ok", ml: health });
  } catch (e) {
    res.status(503).json({ status: "unavailable", error: e.message });
  }
});

// ── Global error handler ────────────────────────────────────────────────────
app.use((err, _req, res, _next) => {
  console.error(err);
  res.status(err.status || 500).json({ error: err.message || "Internal server error" });
});

// ── DB + Start ───────────────────────────────────────────────────────────────
mongoose
  .connect(MONGO_URI)
  .then(() => {
    console.log("✅  MongoDB connected");
    app.listen(PORT, () =>
      console.log(`🚀  Server running on http://localhost:${PORT}`)
    );
  })
  .catch((err) => {
    console.error("❌  MongoDB connection failed:", err.message);
    process.exit(1);
  });
