import mongoose from "mongoose";

const candidateSchema = new mongoose.Schema(
  {
    jobId: { type: mongoose.Schema.Types.ObjectId, ref: "Job", required: true },
    filename: { type: String, required: true },

    // Anonymised data from ML /parse-resume
    anonymisedText: { type: String, default: "" },
    skills: [String],
    experienceYears: { type: Number, default: 0 },
    jobTitles: [String],
    education: [String],

    // Score data from ML /score-candidate
    tfidfScore: { type: Number, default: null },
    sbertScore: { type: Number, default: null },
    finalScore: { type: Number, default: null },
    matchedSkills: [String],
    missingSkills: [String],
    skillCoverage: { type: Number, default: null },
    recommendation: { type: String, default: null },

    // Metadata
    status: {
      type: String,
      enum: ["pending", "parsed", "scored", "error"],
      default: "pending",
    },
    errorMessage: { type: String, default: null },

    // Demographic group label (optional, for fairness analysis)
    group: { type: String, default: null },
  },
  { timestamps: true }
);

export default mongoose.model("Candidate", candidateSchema);
