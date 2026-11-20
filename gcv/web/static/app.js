// gcv Label tab — vanilla Alpine + canvas
const COLOURS = ["#2ecc71","#e74c3c","#3498db","#f39c12","#9b59b6","#1abc9c","#e67e22","#ecf0f1","#95a5a6"];

function uid() { return "b_" + Math.random().toString(36).slice(2, 8); }

function gcv() {
  return {
    // --- top state
    tab: "label",
    status: "ready",
    uploadMsg: "",
    projects: [],

    // --- project state
    project: null,
    classes: [],
    frames: {},           // {frame_n: [box, ...]}
    frame: 0,
    playing: false,
    currentClass: null,
    selectedBoxId: null,

    // --- input binding
    newClassName: "",

    // --- auto-label state
    plugins: [],
    inferModel: "",
    inferThreshold: 0.2,
    inferMode: "merge",
    inferring: false,
    inferMsg: "",

    // --- progress bar
    busy: {active: false, label: "", percent: -1},

    // --- chooser / dropzone
    dragOver: false,

    // --- toasts
    toasts: [],

    // --- dedup sampling on export
    keepPct: 1.0,
    dedupMsg: "",
    dedupTimer: null,

    // --- video edit (trim / splice)
    inPoint: null,
    outPoint: null,

    // --- drag-to-splice overlay
    dragFile: false,
    dragDepth: 0,
    dragZone: null,

    // --- right-click context menu
    ctxMenu: {open: false, x: 0, y: 0, type: "", target: null},

    // --- interaction state
    dragging: null,       // {mode: 'draw'|'move'|'resize', boxId?, handle?, startX, startY, origBox?}
    saveTimer: null,

    async init() {
      await this.refreshProjects();
      await this.loadPlugins();
      document.addEventListener("keydown", e => this.onKey(e));
      window.addEventListener("resize", () => this.redraw());
    },

    startBusy(label, percent = -1) {
      this.busy = {active: true, label, percent};
    },
    setBusy(percent, label) {
      if (label !== undefined) this.busy.label = label;
      if (percent !== undefined) this.busy.percent = percent;
    },
    stopBusy() {
      this.busy = {active: false, label: "", percent: -1};
    },

    toast(message, type = "info") {
      const id = Math.random().toString(36).slice(2, 8);
      this.toasts.push({id, message, type});
      setTimeout(() => {
        this.toasts = this.toasts.filter(t => t.id !== id);
      }, 3500);
    },

    async loadPlugins() {
      try {
        this.plugins = await (await fetch("/api/plugins")).json();
        const firstAvail = this.plugins.find(p => p.available);
        if (firstAvail) this.inferModel = firstAvail.name;
      } catch { this.plugins = []; }
    },

    async runInference() {
      if (!this.project || this.classes.length === 0 || this.inferring) return;
      this.inferring = true;
      this.inferMsg = "starting job…";
      this.status = "inferring…";
      this.startBusy(`Loading ${this.inferModel}…`, 0);
      try {
        const r = await fetch(`/api/projects/${this.project.id}/infer`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            model: this.inferModel,
            threshold: this.inferThreshold,
            mode: this.inferMode,
          }),
        });
        if (!r.ok) {
          const err = await r.json().catch(() => ({error: r.statusText}));
          throw new Error(err.error || r.statusText);
        }
        const {job_id, total, mode} = await r.json();
        if (mode === "replace") {
          // Clear existing model boxes immediately so the canvas reflects the run
          for (const k of Object.keys(this.frames)) {
            this.frames[k] = (this.frames[k] || []).filter(b => b.source !== "model");
          }
          this.redraw();
        }
        await this.pollJob(job_id, total);
      } catch (e) {
        this.inferMsg = "failed: " + e.message;
        this.toast("Inference failed: " + e.message, "error");
        this.inferring = false;
        this.status = "ready";
        this.stopBusy();
      }
    },

    async pollJob(jobId, total) {
      let cursor = 0;
      const tick = async () => {
        let j;
        try {
          const r = await fetch(`/api/jobs/${jobId}?since=${cursor}`);
          if (!r.ok) throw new Error("job disappeared");
          j = await r.json();
        } catch (e) {
          this.inferMsg = "poll failed: " + e.message;
          this.toast("Poll failed: " + e.message, "error");
          this.inferring = false;
          this.status = "ready";
          this.stopBusy();
          return;
        }

        // Apply streamed frame results in place for real-time rendering
        if (j.new_frames && j.new_frames.length) {
          for (const u of j.new_frames) {
            const key = String(u.frame_i);
            const kept = (this.frames[key] || []).filter(b => b.source !== "model");
            this.frames[key] = kept.concat(u.boxes);
          }
          this.redraw();
          cursor = j.cursor;
        }

        const pct = j.total > 0 ? (j.done / j.total) * 100 : -1;
        const etaStr = j.eta_s ? ` · ETA ${this.fmtDuration(j.eta_s)}` : "";
        const label = `${j.model} — ${j.done} / ${j.total} frames${etaStr}`;
        this.setBusy(pct, label);
        this.inferMsg = label;

        if (j.status === "running" || j.status === "pending") {
          setTimeout(tick, 400);
          return;
        }

        if (j.status === "done") {
          this.inferMsg = `added ${j.added} boxes · ${j.frames_touched} frames · ${this.fmtDuration(j.elapsed_s)}`;
          this.toast(`Added ${j.added} boxes in ${this.fmtDuration(j.elapsed_s)}`, "success");
          // Re-sync from disk in case autosave races mid-run
          const fresh = await (await fetch(`/api/projects/${this.project.id}`)).json();
          this.frames = fresh.annotations.frames || {};
          this.redraw();
        } else if (j.status === "error") {
          this.inferMsg = "failed: " + j.error;
          this.toast("Inference failed: " + j.error, "error");
        }
        this.inferring = false;
        this.status = "ready";
        this.stopBusy();
      };
      tick();
    },

    async trimToNewProject() {
      if (!this.project || this.inPoint === null || this.outPoint === null) return;
      if (this.outPoint <= this.inPoint) return;
      this.startBusy(`Trimming frames ${this.inPoint}-${this.outPoint}…`, -1);
      try {
        const r = await fetch(`/api/projects/${this.project.id}/trim`, {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({start: this.inPoint, end: this.outPoint}),
        });
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
        const meta = await r.json();
        this.toast(`Trimmed → new project (${meta.total_frames} frames, boxes kept)`, "success");
        await this.refreshProjects();
        await this.loadProject(meta.id);
        this.inPoint = this.outPoint = null;
      } catch (e) {
        this.toast("Trim failed: " + e.message, "error");
      } finally {
        this.stopBusy();
      }
    },

    async splice(position, event) {
      const file = event.target.files[0];
      event.target.value = "";
      await this.spliceFile(position, file);
    },

    async spliceFile(position, file) {
      if (!file || !this.project) return;
      this.startBusy(`${position === "before" ? "Prepending" : "Appending"} ${file.name}… (re-encoding)`, -1);
      const fd = new FormData();
      fd.append("video", file);
      fd.append("position", position);
      try {
        const r = await fetch(`/api/projects/${this.project.id}/splice`, {method: "POST", body: fd});
        if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
        const meta = await r.json();
        this.toast(`Spliced → new project (${meta.total_frames} frames; re-label required)`, "success");
        await this.refreshProjects();
        await this.loadProject(meta.id);
      } catch (e) {
        this.toast("Splice failed: " + e.message, "error");
      } finally {
        this.stopBusy();
      }
    },

    // ---------- drag-to-splice ----------
    onEditorDragEnter(e) {
      if (!this.project || !e.dataTransfer || !Array.from(e.dataTransfer.types).includes("Files")) return;
      this.dragDepth++;
      this.dragFile = true;
    },
    onEditorDragLeave(e) {
      if (!this.dragFile) return;
      this.dragDepth--;
      if (this.dragDepth <= 0) {
        this.dragFile = false;
        this.dragDepth = 0;
        this.dragZone = null;
      }
    },
    onEditorDrop(e, position) {
      const file = e.dataTransfer.files[0];
      this.dragFile = false; this.dragDepth = 0; this.dragZone = null;
      if (file) this.spliceFile(position, file);
    },

    // ---------- right-click context menu ----------
    openContextMenu(e, type) {
      if (!this.project) return;
      // margin so the menu doesn't fall off the viewport
      const maxX = window.innerWidth - 220;
      const maxY = window.innerHeight - 260;
      let target = null;
      if (type === "canvas") {
        const p = this.stageCoords(e);
        const hit = this.hitTest(p.x, p.y);
        if (hit) {
          this.selectedBoxId = hit.box.id;
          this.redraw();
          target = hit.box;
          type = "box";
        }
      } else if (type === "timeline") {
        const rect = e.currentTarget.getBoundingClientRect();
        const t = (e.clientX - rect.left) / rect.width;
        target = Math.max(0, Math.min(this.project.total_frames - 1,
                 Math.round(t * this.project.total_frames)));
      }
      this.ctxMenu = {
        open: true,
        x: Math.min(e.clientX, maxX),
        y: Math.min(e.clientY, maxY),
        type, target,
      };
    },

    ctxMenuItems() {
      const t = this.ctxMenu.type;
      if (t === "box") {
        const b = this.ctxMenu.target;
        const items = [
          {label: "Delete box", danger: true, action: () => b && this.deleteBox(b.id)},
          {label: "Duplicate to next frame", action: () => this.duplicateBoxToNext(b)},
          {label: "Duplicate forward 10 frames", action: () => this.duplicateBoxForward(b, 10)},
        ];
        for (const c of this.classes) {
          items.push({
            label: `Set class → ${c.name}`,
            action: () => { if (b) { b.id; b.class_id = c.id; this.redraw(); this.save(); } },
          });
        }
        return items;
      }
      if (t === "canvas") {
        return [
          {label: "Clear all boxes on this frame", danger: true,
           action: () => { this.frames[this.frame] = []; this.redraw(); this.save(); }},
          {label: "Copy boxes from previous frame",
           action: () => this.copyBoxesFromPrev()},
          {label: "Copy boxes from next frame",
           action: () => this.copyBoxesFromNext()},
        ];
      }
      if (t === "timeline") {
        const f = this.ctxMenu.target;
        return [
          {label: `Jump to frame ${f}`, action: () => { this.frame = f; this.seekFrame(); }},
          {label: `Mark in here (${f})`, action: () => { this.inPoint = f; }},
          {label: `Mark out here (${f})`, action: () => { this.outPoint = f; }},
          {label: "Clear in/out", action: () => { this.inPoint = null; this.outPoint = null; }},
        ];
      }
      return [];
    },

    duplicateBoxToNext(b) {
      if (!b || this.frame + 1 >= this.project.total_frames) return;
      const nf = this.frame + 1;
      (this.frames[nf] ||= []).push({
        ...b,
        id: "b_" + Math.random().toString(36).slice(2, 8),
        source: "manual",
      });
      this.save();
      this.step(1);
    },

    duplicateBoxForward(b, n) {
      if (!b) return;
      for (let i = 1; i <= n && this.frame + i < this.project.total_frames; i++) {
        (this.frames[this.frame + i] ||= []).push({
          ...b,
          id: "b_" + Math.random().toString(36).slice(2, 8),
          source: "manual",
        });
      }
      this.save();
      this.redraw();
    },

    copyBoxesFromPrev() {
      const prev = this.frames[this.frame - 1];
      if (!prev || prev.length === 0) { this.toast("no boxes on previous frame", "error"); return; }
      this.frames[this.frame] = prev.map(b => ({
        ...b, id: "b_" + Math.random().toString(36).slice(2, 8), source: "manual",
      }));
      this.redraw();
      this.save();
    },

    copyBoxesFromNext() {
      const nxt = this.frames[this.frame + 1];
      if (!nxt || nxt.length === 0) { this.toast("no boxes on next frame", "error"); return; }
      this.frames[this.frame] = nxt.map(b => ({
        ...b, id: "b_" + Math.random().toString(36).slice(2, 8), source: "manual",
      }));
      this.redraw();
      this.save();
    },

    fmtDuration(s) {
      s = Math.max(0, Math.round(s));
      if (s < 60) return s + "s";
      const m = Math.floor(s / 60), r = s % 60;
      return `${m}m ${r}s`;
    },

    drawTimeline(project, classes, frames, inPoint = null, outPoint = null) {
      // x-effect reads project/classes/frames so this redraws on any change
      if (!project) return;
      const c = document.getElementById("timeline");
      if (!c) return;
      const w = c.clientWidth;
      const h = c.clientHeight;
      c.width = w; c.height = h;
      const ctx = c.getContext("2d");
      ctx.clearRect(0, 0, w, h);
      const total = project.total_frames || 1;
      const rows = Math.max(1, classes.length);
      const rowH = Math.max(3, Math.floor((h - 2) / rows));
      // row backgrounds
      for (let i = 0; i < rows; i++) {
        ctx.fillStyle = "rgba(255,255,255,0.03)";
        ctx.fillRect(0, i * rowH + 1, w, rowH - 1);
      }
      // ticks per frame per class
      for (const [key, boxes] of Object.entries(frames || {})) {
        const f = parseInt(key, 10);
        const x = (f / total) * w;
        for (const b of boxes) {
          const rowIdx = classes.findIndex(cl => cl.id === b.class_id);
          if (rowIdx < 0) continue;
          ctx.fillStyle = classes[rowIdx].colour;
          ctx.fillRect(x, rowIdx * rowH + 2, Math.max(1, w / total), rowH - 2);
        }
      }
      // trim range
      if (inPoint !== null && outPoint !== null && outPoint > inPoint) {
        const ix = (inPoint / total) * w;
        const ox = (outPoint / total) * w;
        ctx.fillStyle = "rgba(74, 158, 255, 0.18)";
        ctx.fillRect(ix, 0, ox - ix, h);
        ctx.strokeStyle = "rgba(74, 158, 255, 0.9)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(ix, 0); ctx.lineTo(ix, h);
        ctx.moveTo(ox, 0); ctx.lineTo(ox, h);
        ctx.stroke();
      } else {
        if (inPoint !== null) {
          const x = (inPoint / total) * w;
          ctx.strokeStyle = "rgba(74, 158, 255, 0.9)";
          ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
        }
        if (outPoint !== null) {
          const x = (outPoint / total) * w;
          ctx.strokeStyle = "rgba(74, 158, 255, 0.9)";
          ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke();
        }
      }

      // playhead
      const px = ((this.frame || 0) / total) * w;
      ctx.strokeStyle = "rgba(255,255,255,0.8)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, h); ctx.stroke();
    },

    // --------- projects list
    async refreshProjects() {
      this.projects = await (await fetch("/api/projects")).json();
    },

    async openFolder(which) {
      try {
        const r = await fetch("/api/open_folder", {
          method: "POST",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({which}),
        });
        const j = await r.json();
        if (!r.ok) { this.status = "open failed: " + (j.error || r.statusText); return; }
        this.status = "opened " + j.path;
        setTimeout(() => this.status = "ready", 1500);
      } catch (e) { this.status = "open failed: " + e.message; }
    },

    async delProject(id) {
      if (!confirm("Delete project " + id + "?")) return;
      await fetch("/api/projects/" + id, {method: "DELETE"});
      if (this.project && this.project.id === id) this.closeProject();
      await this.refreshProjects();
    },

    async loadProject(id) {
      this.status = "loading…";
      const r = await (await fetch("/api/projects/" + id)).json();
      this.project = {id, ...r.meta};
      this.classes = r.annotations.classes || [];
      this.frames = r.annotations.frames || {};
      const preset = r.annotations.preset || {};
      if (preset.model)     this.inferModel     = preset.model;
      if (preset.threshold !== undefined) this.inferThreshold = preset.threshold;
      if (preset.mode)      this.inferMode      = preset.mode;
      this.currentClass = this.classes[0]?.id ?? null;
      this.frame = 0;
      this.selectedBoxId = null;
      this.$nextTick(() => this.seekFrame());
      this.status = "ready";
    },

    closeProject() {
      this.project = null;
      this.frames = {};
      this.classes = [];
      this.refreshProjects();
    },

    // --------- upload
    async onDrop(e) {
      const f = e.dataTransfer.files[0];
      if (f) await this.upload(f);
    },
    async onPick(e) {
      const f = e.target.files[0];
      if (f) await this.upload(f);
    },
    async upload(file) {
      this.uploadMsg = "";
      this.startBusy(`Uploading ${file.name}…`, 0);
      const fd = new FormData();
      fd.append("video", file);
      try {
        const meta = await new Promise((resolve, reject) => {
          const xhr = new XMLHttpRequest();
          xhr.upload.onprogress = e => {
            if (e.lengthComputable) this.setBusy((e.loaded / e.total) * 100);
          };
          xhr.upload.onload = () => {
            this.setBusy(-1, "Transcoding & extracting frames (this is ffmpeg)…");
          };
          xhr.onload = () => {
            if (xhr.status >= 200 && xhr.status < 300) {
              try { resolve(JSON.parse(xhr.responseText)); }
              catch { reject(new Error("bad JSON from server")); }
            } else {
              let msg = xhr.responseText || xhr.statusText;
              try { msg = JSON.parse(xhr.responseText).error || msg; } catch {}
              reject(new Error(msg));
            }
          };
          xhr.onerror = () => reject(new Error("network error"));
          xhr.open("POST", "/api/projects?fps=10");
          xhr.send(fd);
        });
        await this.loadProject(meta.id);
        this.toast(`Loaded ${meta.name} — ${meta.total_frames} frames`, "success");
      } catch (e) {
        this.uploadMsg = "failed: " + e.message;
        this.toast("Upload failed: " + e.message, "error");
      } finally {
        this.stopBusy();
      }
    },

    async refreshDedup() {
      if (!this.project) return;
      clearTimeout(this.dedupTimer);
      this.dedupTimer = setTimeout(async () => {
        if (this.keepPct >= 1) { this.dedupMsg = "All labelled frames exported"; return; }
        this.dedupMsg = "computing…";
        try {
          const r = await fetch(`/api/projects/${this.project.id}/dedup_preview?keep_pct=${this.keepPct}`);
          const j = await r.json();
          this.dedupMsg = `Keep ${j.kept} / ${j.total} frames (drop ${j.dropped} near-duplicates)`;
        } catch (e) { this.dedupMsg = "preview failed: " + e.message; }
      }, 250);
    },

    async exportCoco() {
      if (!this.project) return;
      this.startBusy("Building COCO export…", -1);
      try {
        const r = await fetch(`/api/projects/${this.project.id}/export?keep_pct=${this.keepPct}`);
        if (!r.ok) throw new Error(await r.text());
        const blob = await r.blob();
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = `${this.project.id}_coco.zip`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        this.status = "exported";
        this.toast("COCO export downloaded", "success");
        setTimeout(() => this.status = "ready", 1200);
      } catch (e) {
        this.status = "export failed: " + e.message;
        this.toast("Export failed: " + e.message, "error");
      } finally {
        this.stopBusy();
      }
    },

    // --------- playback
    get vid() { return document.getElementById("vid"); },
    get canvas() { return document.getElementById("overlay"); },

    onVidReady() {
      this.fitCanvas();
      this.redraw();
    },
    fitCanvas() {
      const c = this.canvas, v = this.vid;
      if (!c || !v) return;
      c.width = v.clientWidth;
      c.height = v.clientHeight;
    },
    seekFrame() {
      const v = this.vid;
      if (!v || !this.project) return;
      v.currentTime = this.frame / this.project.fps + 1e-4;
      this.redraw();
      this.drawTimeline(this.project, this.classes, this.frames);
    },
    onTime() {
      if (!this.playing) return;
      const f = Math.floor(this.vid.currentTime * this.project.fps);
      if (f !== this.frame) {
        this.frame = f;
        this.redraw();
      }
    },
    togglePlay() {
      const v = this.vid;
      if (this.playing) { v.pause(); this.playing = false; }
      else              { v.play().catch(()=>{}); this.playing = true; }
    },
    step(n) {
      this.playing = false; this.vid.pause();
      const max = this.project.total_frames - 1;
      this.frame = Math.max(0, Math.min(max, this.frame + n));
      this.seekFrame();
    },

    // --------- classes
    addClass() {
      const name = (this.newClassName || "").trim();
      if (!name) return;
      const id = (Math.max(0, ...this.classes.map(c => c.id)) || 0) + 1;
      this.classes.push({
        id, name,
        colour: COLOURS[this.classes.length % COLOURS.length],
        queries: [name],
      });
      if (this.currentClass === null) this.currentClass = id;
      this.newClassName = "";
      this.save();
    },

    setClassQueries(c, text) {
      const qs = text.split(",").map(s => s.trim()).filter(Boolean);
      c.queries = qs.length ? qs : [c.name];
    },
    removeClass(id) {
      if (!confirm("Remove class and all its boxes?")) return;
      this.classes = this.classes.filter(c => c.id !== id);
      for (const k of Object.keys(this.frames)) {
        this.frames[k] = this.frames[k].filter(b => b.class_id !== id);
      }
      if (this.currentClass === id) this.currentClass = this.classes[0]?.id ?? null;
      this.redraw();
      this.save();
    },
    nameOf(id)   { return this.classes.find(c => c.id === id)?.name ?? "?"; },
    colourOf(id) { return this.classes.find(c => c.id === id)?.colour ?? "#fff"; },

    // --------- boxes
    currentBoxes() { return this.frames[this.frame] || []; },

    addBox(x, y, w, h) {
      if (this.currentClass === null) {
        this.status = "pick or add a class first";
        return null;
      }
      const b = {
        id: uid(), class_id: this.currentClass,
        x: Math.round(x), y: Math.round(y),
        w: Math.round(w), h: Math.round(h),
        source: "manual", confidence: null,
      };
      (this.frames[this.frame] ||= []).push(b);
      this.selectedBoxId = b.id;
      this.save();
      return b;
    },

    deleteBox(id) {
      const arr = this.frames[this.frame];
      if (!arr) return;
      this.frames[this.frame] = arr.filter(b => b.id !== id);
      if (this.selectedBoxId === id) this.selectedBoxId = null;
      this.redraw();
      this.save();
    },

    // --------- canvas interaction
    stageCoords(e) {
      const r = this.canvas.getBoundingClientRect();
      const sx = this.project.width / r.width;
      const sy = this.project.height / r.height;
      return {
        x: (e.clientX - r.left) * sx,
        y: (e.clientY - r.top)  * sy,
        cx: e.clientX - r.left,
        cy: e.clientY - r.top,
      };
    },

    hitTest(x, y) {
      const boxes = this.currentBoxes();
      // reverse so top-most wins
      for (let i = boxes.length - 1; i >= 0; i--) {
        const b = boxes[i];
        const handle = this.hitHandle(b, x, y);
        if (handle) return {box: b, handle};
        if (x >= b.x && x <= b.x+b.w && y >= b.y && y <= b.y+b.h) {
          return {box: b, handle: null};
        }
      }
      return null;
    },

    hitHandle(b, x, y) {
      const h = 8 * (this.project.width / this.canvas.width);
      const corners = {
        nw: [b.x, b.y], ne: [b.x+b.w, b.y],
        sw: [b.x, b.y+b.h], se: [b.x+b.w, b.y+b.h],
      };
      for (const [name, [cx, cy]] of Object.entries(corners)) {
        if (Math.abs(x-cx) < h && Math.abs(y-cy) < h) return name;
      }
      return null;
    },

    onDown(e) {
      if (!this.project) return;
      const p = this.stageCoords(e);
      const hit = this.hitTest(p.x, p.y);
      if (hit) {
        this.selectedBoxId = hit.box.id;
        this.dragging = hit.handle
          ? {mode: "resize", boxId: hit.box.id, handle: hit.handle, startX: p.x, startY: p.y, origBox: {...hit.box}}
          : {mode: "move",   boxId: hit.box.id, startX: p.x, startY: p.y, origBox: {...hit.box}};
      } else {
        // draw new box
        const b = this.addBox(p.x, p.y, 1, 1);
        if (b) {
          this.dragging = {mode: "draw", boxId: b.id, startX: p.x, startY: p.y};
        }
      }
      this.redraw();
    },

    onMove(e) {
      if (!this.project) return;
      const p = this.stageCoords(e);
      if (!this.dragging) {
        // hover cursor hint
        const hit = this.hitTest(p.x, p.y);
        this.canvas.style.cursor = hit?.handle ? "nwse-resize" : (hit ? "move" : "crosshair");
        return;
      }
      const d = this.dragging;
      const b = this.frames[this.frame].find(x => x.id === d.boxId);
      if (!b) return;
      if (d.mode === "draw") {
        b.x = Math.min(d.startX, p.x);
        b.y = Math.min(d.startY, p.y);
        b.w = Math.abs(p.x - d.startX);
        b.h = Math.abs(p.y - d.startY);
      } else if (d.mode === "move") {
        b.x = d.origBox.x + (p.x - d.startX);
        b.y = d.origBox.y + (p.y - d.startY);
      } else if (d.mode === "resize") {
        const o = d.origBox;
        let x1 = o.x, y1 = o.y, x2 = o.x+o.w, y2 = o.y+o.h;
        if (d.handle.includes("n")) y1 = p.y;
        if (d.handle.includes("s")) y2 = p.y;
        if (d.handle.includes("w")) x1 = p.x;
        if (d.handle.includes("e")) x2 = p.x;
        b.x = Math.min(x1, x2); b.y = Math.min(y1, y2);
        b.w = Math.abs(x2-x1); b.h = Math.abs(y2-y1);
      }
      // clamp
      b.x = Math.max(0, Math.min(this.project.width-1,  b.x));
      b.y = Math.max(0, Math.min(this.project.height-1, b.y));
      b.w = Math.max(1, Math.min(this.project.width  - b.x, b.w));
      b.h = Math.max(1, Math.min(this.project.height - b.y, b.h));
      this.redraw();
    },

    onUp(e) {
      if (this.dragging) {
        // kill tiny accidental boxes from a click
        const b = this.frames[this.frame]?.find(x => x.id === this.dragging.boxId);
        if (b && this.dragging.mode === "draw" && (b.w < 3 || b.h < 3)) {
          this.deleteBox(b.id);
        }
        this.save();
      }
      this.dragging = null;
    },

    // --------- drawing
    redraw() {
      const c = this.canvas; if (!c) return;
      this.fitCanvas();
      const ctx = c.getContext("2d");
      ctx.clearRect(0, 0, c.width, c.height);
      if (!this.project) return;
      const sx = c.width / this.project.width;
      const sy = c.height / this.project.height;
      const boxes = this.currentBoxes();
      for (const b of boxes) {
        const col = this.colourOf(b.class_id);
        ctx.strokeStyle = col;
        ctx.lineWidth = b.id === this.selectedBoxId ? 3 : 2;
        ctx.strokeRect(b.x*sx, b.y*sy, b.w*sx, b.h*sy);
        // label
        ctx.fillStyle = col;
        ctx.font = "12px system-ui";
        const label = this.nameOf(b.class_id);
        const w = ctx.measureText(label).width + 8;
        ctx.fillRect(b.x*sx, b.y*sy - 16, w, 16);
        ctx.fillStyle = "#000";
        ctx.fillText(label, b.x*sx + 4, b.y*sy - 4);
        // handles on selection
        if (b.id === this.selectedBoxId) {
          const hs = 6;
          ctx.fillStyle = col;
          for (const [hx, hy] of [[b.x,b.y],[b.x+b.w,b.y],[b.x,b.y+b.h],[b.x+b.w,b.y+b.h]]) {
            ctx.fillRect(hx*sx - hs/2, hy*sy - hs/2, hs, hs);
          }
        }
      }
    },

    // --------- keyboard
    onKey(e) {
      if (!this.project) return;
      const inField = /INPUT|TEXTAREA/.test(document.activeElement?.tagName || "");
      if (inField) return;
      if (e.key === " ")                    { e.preventDefault(); this.togglePlay(); }
      else if (e.key === "ArrowLeft")       { this.step(e.shiftKey ? -10 : -1); }
      else if (e.key === "ArrowRight")      { this.step(e.shiftKey ?  10 :  1); }
      else if (e.key === "Backspace" || e.key === "Delete") {
        if (this.selectedBoxId) { e.preventDefault(); this.deleteBox(this.selectedBoxId); }
      }
      else if (/^[1-9]$/.test(e.key)) {
        const idx = parseInt(e.key, 10) - 1;
        const c = this.classes[idx];
        if (c) this.currentClass = c.id;
      }
      else if (e.key === "i" || e.key === "I") { this.inPoint = this.frame; }
      else if (e.key === "o" || e.key === "O") { this.outPoint = this.frame; }
    },

    // --------- autosave
    save() {
      if (!this.project) return;
      clearTimeout(this.saveTimer);
      this.saveTimer = setTimeout(async () => {
        this.status = "saving…";
        await fetch(`/api/projects/${this.project.id}/annotations`, {
          method: "PUT",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({
            version: 1,
            fps: this.project.fps,
            total_frames: this.project.total_frames,
            classes: this.classes,
            frames: this.frames,
            preset: {
              model: this.inferModel,
              threshold: this.inferThreshold,
              mode: this.inferMode,
            },
          }),
        });
        this.status = "saved";
        setTimeout(() => this.status = "ready", 800);
      }, 300);
    },
  };
}
