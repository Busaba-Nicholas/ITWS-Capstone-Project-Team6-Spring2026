import { useState, useEffect } from "react";
import PotreeViewer from "@/components/PotreeViewer.jsx";
import UploadModal from "@/components/UploadModal.jsx";
import StatusBadge from "@/components/StatusBadge.jsx";
import { BASE_API_URL } from "../scripts/config.js";
import ToolTip from "@/components/ToolTip.jsx";

const DEFAULT_MODELS = [
  { key: "s3dis",      label: "PointNet++ S3DIS (13-Class)",   available: true },
  { key: "mep_8class", label: "MEP 8-Class",                   available: true },
  { key: "mep_binary", label: "MEP Binary (MEP vs non-MEP)",   available: true },
  { key: "mep_only",   label: "MEP Only (4-Class)",             available: true },
];

export default function PotreePage() {
  const [pointClouds, setPointClouds] = useState({});
  const [selectedPointCloud, setSelectedPointCloud] = useState(null);
  const [uploadModalOpen, setUploadModalOpen] = useState(false);
  const [isSemSegUploading, setIsSemSegUploading] = useState(false);

  // Model selection
  const [models, setModels] = useState(DEFAULT_MODELS);
  const [selectedModel, setSelectedModel] = useState("s3dis");

  // Fetch available models from backend on mount
  useEffect(() => {
    fetch(`${BASE_API_URL}/api/models`)
      .then((r) => r.json())
      .then((data) => { if (Array.isArray(data) && data.length > 0) setModels(data); })
      .catch(() => {/* keep defaults */});
  }, []);

  async function fetchPointClouds() {
    try {
      const response = await fetch(`${BASE_API_URL}/api/pointclouds`);
      const data = await response.json();
      setPointClouds(data);
    } catch (error) {
      console.error("Error fetching point clouds:", error);
    }
  }

  async function deletePointCloud(name) {
    if (!window.confirm(`Are you sure you want to delete point cloud "${name}"?`)) {
      return false;
    }

    try {
      const response = await fetch(`${BASE_API_URL}/api/pointclouds/delete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name }),
      });

      if (!response.ok) {
        const err = await response.json();
        alert("Delete failed: " + (err.error || "Unknown error"));
        return false;
      }

      await fetchPointClouds();

      if (selectedPointCloud === name) {
        setSelectedPointCloud(null);
      }

      return true;
    } catch (error) {
      alert("Error deleting point cloud: " + error.message);
      return false;
    }
  }

  async function processSemSegPotree(file) {
    if (!file) return;

    const name = prompt(
      "Enter a name for this segmentation result (no spaces):",
      file.name.replace(".txt", "").replace(/\s+/g, "_") + "_semseg"
    );
    if (!name) return;

    setIsSemSegUploading(true);

    try {
      const formData = new FormData();
      formData.append("file", file);
      formData.append("name", name);
      formData.append("description", `Semantic segmentation of ${file.name}`);
      formData.append("model", selectedModel);

      const res = await fetch(`${BASE_API_URL}/predict_sem_seg_potree`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();

      if (data.error) {
        alert("Error: " + data.error);
        setIsSemSegUploading(false);
        return;
      }

      const pollName = data.name;

      const poll = setInterval(async () => {
        try {
          const response = await fetch(`${BASE_API_URL}/api/pointclouds`);
          const statusData = await response.json();
          setPointClouds(statusData);

          const allClouds = Object.entries(statusData).flatMap(([status, entries]) =>
            entries.map(([cloudName]) => ({ name: cloudName, status }))
          );

          const thisCloud = allClouds.find((c) => c.name === pollName);

          if (thisCloud?.status === "successful") {
            clearInterval(poll);
            setIsSemSegUploading(false);
            setSelectedPointCloud(pollName);
          } else if (thisCloud?.status === "error") {
            clearInterval(poll);
            setIsSemSegUploading(false);
            alert("Semantic segmentation finished, but Potree conversion failed.");
          }
        } catch (error) {
          console.error("Poll error:", error);
        }
      }, 5000);
    } catch (error) {
      console.error("❌ Sem seg Potree error:", error);
      alert("Error running semantic segmentation.");
      setIsSemSegUploading(false);
    }
  }

  useEffect(() => {
    fetchPointClouds();
    const intervalId = setInterval(fetchPointClouds, 10000);
    return () => clearInterval(intervalId);
  }, []);

  const statusOrder = {
    successful: 0,
    processing: 1,
    error: 2,
  };

  // Convert API shape: {status: [[name, error], ...]} -> [{name, status, error}, ...]
  const pointCloudList = Object.entries(pointClouds)
    .flatMap(([status, entries]) =>
      entries.map(([name, error, description]) => ({
        name,
        status,
        error,
        description,
      }))
    )
    .sort((a, b) => (statusOrder[a.status] ?? 99) - (statusOrder[b.status] ?? 99));

  return (
    <div className="h-[calc(100vh-4rem)] overflow-hidden app-surface text-foreground">
      <div className="max-w-[98%] mx-auto px-3 md:px-4 py-4 h-full">
        <div className="app-frame p-3 md:p-4 h-full flex">
          {/* Sidebar */}
          <aside className="w-72 rounded-2xl card-elevated bg-white flex flex-col overflow-hidden">
            {/* Header */}
            <div className="p-4 border-b border-neutral-200">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-xl font-semibold flex items-center gap-3">
                    <span className="w-1 h-6 bg-gradient-to-b from-[var(--blue-primary)] to-[var(--blue-muted)] rounded-full"></span>
                    Point Clouds
                  </h2>
                  <p className="text-sm text-[color:var(--foreground)]/60 mt-1">
                    Browse uploaded files
                  </p>
                </div>
                <div className="px-2.5 py-1 rounded-lg bg-[var(--blue-primary)]/10 border border-[var(--blue-primary)]/20 text-[var(--blue-primary)] text-sm font-medium">
                  {pointCloudList.length}
                </div>
              </div>
            </div>

            {/* Scrollable content */}
            <div className="flex-1 overflow-y-auto p-3 space-y-2">
              {pointCloudList.length === 0 ? (
                <div className="h-full flex items-center justify-center">
                  <div className="text-center space-y-3 px-4">
                    <div className="mx-auto w-14 h-14 rounded-2xl bg-[var(--muted)] flex items-center justify-center">
                      <svg
                        className="w-7 h-7 text-[color:var(--foreground)]/35"
                        fill="none"
                        stroke="currentColor"
                        viewBox="0 0 24 24"
                      >
                        <path
                          strokeLinecap="round"
                          strokeLinejoin="round"
                          strokeWidth={1.8}
                          d="M19 11H5m14-4H5m14 8H9m-4 4h14"
                        />
                      </svg>
                    </div>
                    <div>
                      <p className="text-sm font-medium text-[color:var(--foreground)]/75">
                        No point clouds available
                      </p>
                      <p className="text-xs text-[color:var(--foreground)]/50 mt-1">
                        Upload a file or run a segmentation job to see it here
                      </p>
                    </div>
                  </div>
                </div>
              ) : (
                pointCloudList.map(({ name, status, error, description }) => (
                  <button
                    key={name}
                    type="button"
                    disabled={status !== "successful"}
                    onClick={() => {
                      if (status === "successful") {
                        setSelectedPointCloud(name);
                      }
                    }}
                    className={`
                      w-full text-left rounded-xl border transition-all duration-200 p-3
                      ${selectedPointCloud === name
                        ? "border-[var(--blue-primary)] bg-[var(--blue-primary)]/5 shadow-sm"
                        : "border-neutral-200 bg-white hover:border-neutral-300 hover:bg-neutral-50"}
                      ${status !== "successful" ? "opacity-70 cursor-default" : "cursor-pointer"}
                    `}
                  >
                    <div className="flex items-start justify-between gap-3">
                      <div className="min-w-0 flex-1">
                        <p className="text-sm font-semibold text-[color:var(--foreground)] truncate">
                          {name}
                        </p>

                        {description && (
                          <p className="text-xs text-[color:var(--foreground)]/55 mt-1 line-clamp-2">
                            {description}
                          </p>
                        )}

                        {error && (
                          <p className="text-xs text-red-600 mt-1 line-clamp-2">
                            {error}
                          </p>
                        )}

                        <div className="mt-2 flex items-center gap-2">
                          <StatusBadge status={status} />
                          {!error && description && <ToolTip type="info" message={description} />}
                          {error && <ToolTip type="error" message={error} />}
                        </div>
                      </div>

                      {status !== "processing" && (
                        <div className="flex items-center gap-1">
                          {status === "successful" && (
                            <a
                              href={`${BASE_API_URL}/api/pointclouds/download/${name}`}
                              download
                              onClick={(e) => e.stopPropagation()}
                              className="shrink-0 w-8 h-8 rounded-lg hover:bg-blue-50 text-[color:var(--foreground)]/55 hover:text-blue-600 flex items-center justify-center transition-colors"
                              aria-label={`Download point cloud ${name}`}
                              title="Download .las file"
                            >
                              ⬇️
                            </a>
                          )}
                          <button
                            onClick={(e) => {
                              e.stopPropagation();
                              deletePointCloud(name);
                            }}
                            className="shrink-0 w-8 h-8 rounded-lg hover:bg-red-50 text-[color:var(--foreground)]/55 hover:text-red-600 flex items-center justify-center transition-colors"
                            aria-label={`Delete point cloud ${name}`}
                            title="Delete point cloud"
                            type="button"
                          >
                            🗑️
                          </button>
                        </div>
                      )}
                    </div>
                  </button>
                ))
              )}
            </div>

            {/* Footer actions */}
            <div className="border-t border-neutral-200 p-3 space-y-2 bg-white">
              {/* Segmentation model selector */}
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-[color:var(--foreground)]/60 uppercase tracking-wider">
                  Segmentation Model
                </label>
                <div className="relative">
                  <select
                    value={selectedModel}
                    onChange={(e) => setSelectedModel(e.target.value)}
                    disabled={isSemSegUploading}
                    className="w-full appearance-none px-3 py-2 pr-8 rounded-lg border border-neutral-300
                               bg-white text-sm text-[color:var(--foreground)] cursor-pointer
                               focus:outline-none focus:ring-2 focus:ring-[var(--blue-primary)]/40
                               focus:border-[var(--blue-primary)] transition-all
                               disabled:opacity-50 disabled:cursor-not-allowed"
                  >
                    {models.map((m) => (
                      <option key={m.key} value={m.key} disabled={!m.available}>
                        {m.label}{!m.available ? " (unavailable)" : ""}
                      </option>
                    ))}
                  </select>
                  <div className="pointer-events-none absolute inset-y-0 right-2.5 flex items-center">
                    <svg className="w-4 h-4 text-neutral-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
                    </svg>
                  </div>
                </div>
              </div>
              <label className={`block w-full text-center py-2.5 rounded-lg text-sm font-medium cursor-pointer transition-opacity ${
                isSemSegUploading
                  ? "bg-emerald-500/70 text-white cursor-not-allowed"
                  : "bg-emerald-600 text-white hover:opacity-90"
              }`}>
                {isSemSegUploading
                  ? "Processing Full-Resolution Sem Seg..."
                  : "Run Full-Resolution Sem Seg"}
                <input
                  type="file"
                  accept=".txt"
                  onChange={(e) => processSemSegPotree(e.target.files[0])}
                  className="hidden"
                  disabled={isSemSegUploading}
                />
              </label>

              <button
                onClick={() => setUploadModalOpen(true)}
                className="w-full bg-[var(--blue-primary)] text-white rounded-lg py-2.5 text-sm font-medium hover:opacity-90 transition-opacity"
              >
                Upload New File
              </button>
            </div>
          </aside>

          {/* Main Panel */}
          <main className="flex-1 ml-4 bg-white rounded-md relative">
            {!selectedPointCloud ? (
              <div className="flex items-center justify-center h-full text-gray-500 text-xl">
                Select a point cloud from the left to view
              </div>
            ) : (
              <PotreeViewer pointcloudName={selectedPointCloud} />
            )}
          </main>
        </div>
      </div>

      <UploadModal
        isOpen={uploadModalOpen}
        onClose={() => setUploadModalOpen(false)}
        onUpload={fetchPointClouds}
      />
    </div>
  );
}