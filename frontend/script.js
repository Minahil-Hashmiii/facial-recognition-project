const API = ""; // same server serves the page and the API

let cameraStream = null;
let webcamLoop = null;
let frameCounter = 0;
let lastFaces = [];
let requestBusy = false;
let processedVideoUrl = null;

// Send requests with browser-managed Basic Authentication.
async function apiFetch(url, options = {}) {
  return fetch(url, {
    ...options,
    credentials: "include",
    headers: {
      ...(options.headers || {}),
      "ngrok-skip-browser-warning": "true"
    }
  });
}

function message(text, kind = "secondary") {
  $("#globalMessage")
    .removeClass()
    .addClass("alert alert-" + kind)
    .text(text);
}

function drawBoxes(ctx, faces) {
  ctx.lineWidth = 3;
  ctx.font = "18px Arial";

  (faces || []).forEach(f => {
    const [x, y, w, h] = f.box;

    ctx.strokeStyle = "#22c55e";
    ctx.fillStyle = "#22c55e";
    ctx.strokeRect(x, y, w, h);

    const label = `${f.name} (${f.distance})`;

    ctx.fillRect(
      x,
      Math.max(0, y - 25),
      ctx.measureText(label).width + 12,
      24
    );

    ctx.fillStyle = "#07111f";
    ctx.fillText(label, x + 6, Math.max(17, y - 7));
  });
}

function showFaces(target, data) {
  const faces = data.faces || [];

  $(target).text(
    (faces.length
      ? faces.map((f, i) =>
          `Face ${i + 1}: ${f.name}, distance=${f.distance}, box=${f.box.join(",")}`
        ).join("\n")
      : "No face detected. Try a clearer, front-facing image."
    ) +
    `\nLatency: ${data.latency_ms} ms | FPS: ${data.fps}`
  );
}

async function checkHealth() {
  try {
    const r = await apiFetch(API + "/api/health");
    if (!r.ok) throw new Error("HTTP " + r.status);
    const d = await r.json();

    message(
      d.model_loaded
        ? "Backend connected; model loaded."
        : "Backend connected, model unavailable.",
      d.model_loaded ? "success" : "warning"
    );
  } catch {
    message("Backend is not running. Start FastAPI first.", "danger");
  }
}

$(function () {
  checkHealth();

  $("#modeTabs button").on("click", function () {
    $("#modeTabs button").removeClass("active");
    $(this).addClass("active");

    $(".mode").addClass("hidden");
    $("#" + $(this).data("mode")).removeClass("hidden");
  });

  // IMAGE RECOGNITION
  $("#imageButton").on("click", async () => {
    const file = $("#imageFile")[0].files[0];

    if (!file) {
      return $("#imageResult").text("Choose an image first.");
    }

    const fd = new FormData();
    fd.append("file", file);

    $("#imageResult").text("Processing...");

    try {
      const r = await apiFetch(API + "/api/recognize/image", {
        method: "POST",
        body: fd
      });

      const d = await r.json();

      if (!r.ok) throw new Error(d.detail || "Request failed");

      const canvas = $("#imageCanvas")[0];
      const ctx = canvas.getContext("2d");
      const preview = new Image();

      preview.onload = () => {
        canvas.width = preview.naturalWidth;
        canvas.height = preview.naturalHeight;

        ctx.drawImage(preview, 0, 0);
        drawBoxes(ctx, d.faces);
      };

      preview.src = URL.createObjectURL(file);

      showFaces("#imageResult", d);

    } catch (e) {
      $("#imageResult").text("Error: " + e.message);
    }
  });

  // VIDEO RECOGNITION
  $("#videoButton").on("click", async () => {
    const file = $("#videoFile")[0].files[0];

    if (!file) {
      return $("#videoResult").text("Choose a video first.");
    }

    const fd = new FormData();
    fd.append("file", file);
    fd.append("frame_skip", $("#frameSkip").val());

    $("#videoResult").text("Processing video...");

    try {
      const r = await apiFetch(API + "/api/recognize/video", {
        method: "POST",
        body: fd
      });

      const d = await r.json();

      if (!r.ok) {
        throw new Error(d.detail || "Request failed");
      }

      $("#videoResult").text("Loading processed video...");

      // Fetch the protected video using browser authentication.
      const videoResponse = await apiFetch(API + d.video_url);

      if (!videoResponse.ok) {
        throw new Error("Could not load processed video.");
      }

      const videoBlob = await videoResponse.blob();

      // Release the previous video URL if one exists.
      if (processedVideoUrl) {
        URL.revokeObjectURL(processedVideoUrl);
      }

      processedVideoUrl = URL.createObjectURL(videoBlob);

      $("#videoResult").html(`
        Processed ${d.processed_frames}/${d.frames} frames;
        FPS: ${d.processing_fps}
        <br><br>
        <video controls width="100%" src="${processedVideoUrl}"></video>
      `);

    } catch (e) {
      $("#videoResult").text("Error: " + e.message);
    }
  });

  // ENROLMENT
  $("#enrollButton").on("click", async () => {
    const name = $("#personName").val().trim();
    const file = $("#enrollFile")[0].files[0];

    if (!name || !file) {
      return $("#enrollResult").text(
        "Enter a name and choose an image."
      );
    }

    const fd = new FormData();
    fd.append("name", name);
    fd.append("file", file);

    try {
      const r = await apiFetch(API + "/api/enroll", {
        method: "POST",
        body: fd
      });

      const d = await r.json();

      if (!r.ok) throw new Error(d.detail || "Request failed");

      $("#enrollResult").text(
        `${d.message} ${d.name}: ${d.samples} sample(s).`
      );

    } catch (e) {
      $("#enrollResult").text("Error: " + e.message);
    }
  });

  // GALLERY
  $("#refreshGallery").on("click", async () => {
    try {
      const r = await apiFetch(API + "/api/gallery");
      const d = await r.json();

      $("#galleryResult").text(
        d.people.length
          ? d.people.map(p =>
              `${p.name}: ${p.samples} sample(s)`
            ).join("\n")
          : "Gallery is empty. Enrol a person first."
      );

    } catch (e) {
      $("#galleryResult").text("Error: " + e.message);
    }
  });

  // WEBCAM
  $("#startCamera").on("click", async () => {
    try {
      cameraStream =
        await navigator.mediaDevices.getUserMedia({ video: true });

      $("#webcamVideo")[0].srcObject = cameraStream;
      await $("#webcamVideo")[0].play();

      frameCounter = 0;
      lastFaces = [];
      cancelAnimationFrame(webcamLoop);
      webcamLoop = requestAnimationFrame(renderWebcam);

      $("#webcamStatus").text(
        "Camera running."
      );

    } catch (e) {
      $("#webcamStatus").text("Camera error: " + e.message);
    }
  });

  $("#stopCamera").on("click", stopCamera);
});

function stopCamera() {
  cancelAnimationFrame(webcamLoop);
  webcamLoop = null;
  lastFaces = [];

  if (cameraStream) {
    cameraStream.getTracks().forEach(t => t.stop());
  }

  cameraStream = null;

  $("#webcamVideo")[0].srcObject = null;
  $("#webcamStatus").text("Camera stopped.");
}

// Draw every frame smoothly; recognise only every Nth frame.
function renderWebcam() {
  if (!cameraStream) return;

  const video = $("#webcamVideo")[0];
  const canvas = $("#webcamCanvas")[0];

  if (video.videoWidth) {
    if (canvas.width !== video.videoWidth) {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
    }
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0);
    drawBoxes(ctx, lastFaces);

    const skip = Math.max(1, parseInt($("#camSkip").val(), 10) || 3);
    frameCounter++;
    if (frameCounter >= skip && !requestBusy) {
      frameCounter = 0;
      sendWebcamFrame();
    }
  }

  webcamLoop = requestAnimationFrame(renderWebcam);
}

async function sendWebcamFrame() {
  const video = $("#webcamVideo")[0];
  const canvas = document.createElement("canvas");

  requestBusy = true;
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  canvas.getContext("2d").drawImage(video, 0, 0);

  const blob = await new Promise(resolve =>
    canvas.toBlob(resolve, "image/jpeg", 0.8)
  );

  const fd = new FormData();
  fd.append("file", blob, "webcam.jpg");

  try {
    const r = await apiFetch(API + "/api/recognize/frame", {
      method: "POST",
      body: fd
    });

    const d = await r.json();

    if (!r.ok) throw new Error(d.detail || "Request failed");

    if (!cameraStream) return;
    lastFaces = d.faces;

    $("#webcamStatus").text(
      d.faces.length
        ? d.faces.map(f =>
            `${f.name} (d=${f.distance})`
          ).join(" | ") + ` | ${d.latency_ms} ms | ${d.fps} FPS`
        : "No face detected."
    );

  } catch (e) {
    $("#webcamStatus").text("Backend error: " + e.message);
  } finally {
    requestBusy = false;
  }
}