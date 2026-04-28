import mongoose from "mongoose";

const jobSchema = new mongoose.Schema(
  {
    title: { type: String, required: true, trim: true },
    company: { type: String, default: "Your Company" },
    description: { type: String, required: true },

    // Bias analysis from ML /detect-bias
    biasScore: { type: Number, default: null },
    mlProbability: { type: Number, default: null },
    ruleHitCount: { type: Number, default: null },
    biasCategories: [String],
    flaggedPhrases: [
      {
        phrase: String,
        category: String,
        suggestion: String,
      },
    ],
    biasSummary: { type: String, default: null },
    biasAnalysedAt: { type: Date, default: null },

    status: {
      type: String,
      enum: ["draft", "analysing", "active", "closed"],
      default: "draft",
    },
  },
  { timestamps: true }
);

export default mongoose.model("Job", jobSchema);
