const form = document.querySelector("#form");
const source = document.querySelector("#source");
const file = document.querySelector("#file");
const status = document.querySelector("#status");
const results = document.querySelector("#results");
const button = form.querySelector("button");

function updateSource() {
  const local = source.value === "local";
  file.required = !local;
  file.accept = source.value === "image" ? "image/*" : ".mp4,.avi,.mov,.mkv,.webm";
  document.querySelector("#upload").hidden = local;
  document.querySelector("#video").hidden = source.value === "image";
}

source.addEventListener("change", () => {
  file.value = "";
  updateSource();
});
updateSource();
fetch("/api/health").then(response => response.json()).then(health => {
  form.querySelector('[value="tesseract"]').disabled = !health.tesseract;
}).catch(() => {});

form.addEventListener("submit", async event => {
  event.preventDefault();
  button.disabled = true;
  results.hidden = true;
  status.textContent = "Đang xử lý…";
  const endpoint = { image: "process_image", video: "process", local: "process_local" };
  const data = new FormData(form);
  if (source.value !== "local") data.set("file", file.files[0]);
  data.set("save_annotated", String(form.elements.save_annotated.checked));

  try {
    const response = await fetch("/api/" + endpoint[source.value], {method: "POST", body: data});
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(typeof payload.detail === "string" ? payload.detail : "Dữ liệu không hợp lệ.");
    }
    const image = document.querySelector("#annotated");
    image.hidden = !payload.annotated_image;
    if (payload.annotated_image) image.src = payload.annotated_image;
    const download = document.querySelector("#download");
    download.hidden = !payload.annotated_video;
    if (payload.annotated_video) download.href = payload.annotated_video;
    const list = document.querySelector("#plates");
    list.replaceChildren();
    for (const row of payload.results) {
      const item = document.createElement("li");
      const picture = document.createElement("img");
      picture.src = row.plate_thumb;
      picture.alt = "Vùng ảnh biển số đã cắt";
      picture.loading = "lazy";
      const text = document.createElement("div");
      const plate = document.createElement("strong");
      plate.textContent = row.plate_text || "Chưa đọc được";
      const detail = document.createElement("small");
      const time = row.frame === undefined ? "" : ` · ${row.time_seconds.toFixed(2)} giây`;
      detail.textContent = (row.syntax_ok ? "Đúng mẫu cú pháp" : "Cần kiểm tra lại") + time;
      text.append(plate, detail);
      item.append(picture, text);
      list.append(item);
    }
    const frameText = payload.processed_frames === undefined ? "" : ` · ${payload.processed_frames} khung hình`;
    status.textContent = payload.results.length
      ? `${payload.results.length} kết quả · ${payload.elapsed} giây${frameText}`
      : `Không tìm thấy ứng viên biển số${frameText}`;
    results.hidden = false;
  } catch (error) {
    status.textContent = error instanceof SyntaxError ? "Máy chủ chưa trả được kết quả." : error.message;
  } finally {
    button.disabled = false;
  }
});
