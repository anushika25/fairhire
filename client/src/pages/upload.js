import { useCallback, useState, useEffect, useRef } from "react";
import { useDropzone } from "react-dropzone";
import { useRouter } from "next/router";
import Link from "next/link";
import Layout from "../components/Layout";
import CandidateCard from "../components/CandidateCard";
import { getJobs, uploadResume, getCandidates, deleteCandidate } from "../services/api";
import clsx from "clsx";

export default function Upload() {
  const router = useRouter();
  const { jobId: qJobId } = router.query;

  const [jobs, setJobs] = useState([]);
  const [selectedJob, setSelectedJob] = useState(qJobId || "");
  const [files, setFiles] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [uploadResults, setUploadResults] = useState([]);
  const [candidates, setCandidates] = useState([]);
  const [error, setError] = useState(null);
  const [polling, setPolling] = useState(false);
  const pollRef = useRef(null);

  useEffect(() => { getJobs().then(setJobs); }, []);
  useEffect(() => { if (qJobId) setSelectedJob(qJobId); }, [qJobId]);

  useEffect(() => {
    if (selectedJob) getCandidates(selectedJob).then(setCandidates);
  }, [selectedJob]);

  // Auto-poll while any candidate is pending/parsed
  useEffect(() => {
    const hasPending = candidates.some((c) => c.status === "pending" || c.status === "parsed");
    if (hasPending && !pollRef.current) {
      setPolling(true);
      pollRef.current = setInterval(async () => {
        const updated = await getCandidates(selectedJob);
        setCandidates(updated);
        const stillPending = updated.some((c) => c.status === "pending" || c.status === "parsed");
        if (!stillPending) {
          clearInterval(pollRef.current);
          pollRef.current = null;
          setPolling(false);
        }
      }, 3000);
    }
    return () => {
      if (!hasPending && pollRef.current) {
        clearInterval(pollRef.current);
        pollRef.current = null;
        setPolling(false);
      }
    };
  }, [candidates, selectedJob]);

  // Cleanup on unmount
  useEffect(() => () => { if (pollRef.current) clearInterval(pollRef.current); }, []);

  const onDrop = useCallback((accepted) => {
    setFiles((prev) => [...prev, ...accepted.filter((f) => f.type === "application/pdf")]);
  }, []);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop, accept: { "application/pdf": [".pdf"] }, multiple: true,
  });

  const removeFile = (name) => setFiles((f) => f.filter((x) => x.name !== name));

  const handleUpload = async () => {
    if (!selectedJob) return setError("Please select a job first.");
    if (!files.length) return setError("Add at least one PDF resume.");
    setError(null);
    setUploading(true);
    const results = [];

    for (const file of files) {
      try {
        const res = await uploadResume(file, selectedJob);
        results.push({ name: file.name, status: "queued", id: res._id });
      } catch (e) {
        results.push({ name: file.name, status: "error", message: e.response?.data?.error || e.message });
      }
    }

    setUploadResults(results);
    setFiles([]);
    setUploading(false);

    // Refresh candidates and start polling
    const updated = await getCandidates(selectedJob);
    setCandidates(updated);
  };

  const handleDelete = async (id) => {
    await deleteCandidate(id);
    setCandidates((c) => c.filter((x) => x._id !== id));
  };

  return (
    <Layout title="Upload Resumes">
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        {/* Upload panel */}
        <div className="lg:col-span-2 space-y-5">
          {/* Job selector */}
          <div className="card p-5 space-y-4">
            <h2 className="font-display text-xl">Select Job</h2>
            <select className="input" value={selectedJob} onChange={(e) => setSelectedJob(e.target.value)}>
              <option value="">— Choose a job —</option>
              {jobs.map((j) => (
                <option key={j._id} value={j._id}>{j.title}</option>
              ))}
            </select>
            {!jobs.length && (
              <p className="text-xs text-slate-light font-body">
                No jobs yet. <Link href="/jobs/new" className="text-sage underline">Create one →</Link>
              </p>
            )}
          </div>

          {/* Dropzone */}
          <div className="card p-5 space-y-4">
            <h2 className="font-display text-xl">Drop Resumes</h2>
            <div {...getRootProps()}
              className={clsx(
                "border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-all duration-200",
                isDragActive ? "border-sage bg-sage/5" : "border-surface-3 hover:border-sage/40 hover:bg-surface-2"
              )}>
              <input {...getInputProps()} />
              <div className="text-3xl mb-2">📄</div>
              <p className="font-body text-sm text-ink/70">
                {isDragActive ? "Drop PDFs here…" : "Drag & drop PDF resumes, or click to browse"}
              </p>
              <p className="text-xs text-slate-light font-body mt-1">Max 10 MB per file</p>
            </div>

            {files.length > 0 && (
              <div className="space-y-2">
                {files.map((f) => (
                  <div key={f.name} className="flex items-center justify-between bg-surface-2 rounded-lg px-3 py-2">
                    <span className="text-xs font-body text-ink truncate">{f.name}</span>
                    <button onClick={() => removeFile(f.name)} className="text-slate-light hover:text-danger text-sm ml-2 shrink-0">×</button>
                  </div>
                ))}
              </div>
            )}

            {error && <p className="text-xs text-danger font-body bg-red-50 rounded-lg px-3 py-2">{error}</p>}

            <button onClick={handleUpload} disabled={uploading || !files.length}
              className={clsx("btn-primary w-full justify-center", (uploading || !files.length) && "opacity-50 cursor-not-allowed")}>
              {uploading ? "Uploading…" : `Upload ${files.length || ""} Resume${files.length !== 1 ? "s" : ""}`}
            </button>
          </div>

          {/* Upload results */}
          {uploadResults.length > 0 && (
            <div className="card p-5 space-y-2">
              <h3 className="font-display text-lg">Upload Results</h3>
              {uploadResults.map((r, i) => (
                <div key={i} className={clsx("flex items-center gap-2 text-xs font-body rounded-lg px-3 py-2",
                  r.status === "queued" ? "bg-green-50 text-green-700" : "bg-red-50 text-red-600")}>
                  <span>{r.status === "queued" ? "✓" : "✗"}</span>
                  <span className="truncate">{r.name}</span>
                  {r.message && <span className="text-red-400 ml-auto">{r.message}</span>}
                </div>
              ))}
              {polling && (
                <div className="flex items-center gap-2 text-xs text-slate-light font-body">
                  <div className="w-3 h-3 border border-sage/30 border-t-sage rounded-full animate-spin" />
                  Scoring in progress…
                </div>
              )}
            </div>
          )}
        </div>

        {/* Candidates panel */}
        <div className="lg:col-span-3 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-xl">
              Candidates {candidates.length > 0 && <span className="text-slate-light">({candidates.length})</span>}
              {polling && <span className="ml-2 text-xs text-sage font-body animate-pulse">● scoring…</span>}
            </h2>
            <div className="flex gap-2">
              <button onClick={() => getCandidates(selectedJob).then(setCandidates)}
                className="btn-secondary text-xs">↻ Refresh</button>
              {selectedJob && (
                <Link href={`/audit?jobId=${selectedJob}`} className="btn-primary text-xs">View Audit</Link>
              )}
            </div>
          </div>

          {!selectedJob ? (
            <div className="card p-10 text-center text-slate-light font-body text-sm">
              Select a job to see candidates.
            </div>
          ) : candidates.length === 0 ? (
            <div className="card p-10 text-center text-slate-light font-body text-sm">
              No candidates yet. Upload some resumes.
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {candidates.map((c) => (
                <CandidateCard key={c._id} candidate={c} onDelete={handleDelete} />
              ))}
            </div>
          )}
        </div>
      </div>
    </Layout>
  );
}
