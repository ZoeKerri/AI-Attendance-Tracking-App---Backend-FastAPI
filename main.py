from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import JSONResponse
from PIL import Image
import shutil
import os
from augment_data import FaceRecognitionSystem

app = FastAPI()

UPLOAD_FOLDER = "data_training"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Khởi tạo FaceRecognitionSystem và load index nếu có
frs = FaceRecognitionSystem()
# nếu file tồn tại thì load
if os.path.exists("face_index.faiss") and os.path.exists("labels.npy"):
    frs.load_index()

# POST: upload ảnh + tên
@app.post("/uploadfile/")
async def upload_and_add(file: UploadFile = File(...), person_name: str = Form(...)):
    file_location = os.path.join(UPLOAD_FOLDER, file.filename)
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    img_pil = Image.open(file_location).convert("RGB")
    new_embeddings, new_labels = frs.add_new_user(img_pil, person_name)

    if new_embeddings:
        frs.add_to_index(new_embeddings, new_labels)
        return JSONResponse(
            content={"message": f"Đã thêm {person_name} vào hệ thống",
                     "added_vectors": len(new_embeddings)}, 
            status_code=200
        )
    else:
        return JSONResponse(content={"message": "Không phát hiện khuôn mặt"}, status_code=400)

# GET: trả về danh sách người đã có trong hệ thống
@app.get("/users/")
async def get_users():
    if frs.all_labels:
        # lấy danh sách tên duy nhất
        users = list(set(frs.all_labels))
        return JSONResponse(content={"users": users}, status_code=200)
    else:
        return JSONResponse(content={"users": []}, status_code=200)
    
# POST: upload ảnh + tìm kiếm
@app.post("/search/")
async def search_face(file: UploadFile = File(...)):
    # Lưu tạm file
    file_location = os.path.join("temp_upload", file.filename)
    os.makedirs("temp_upload", exist_ok=True)
    with open(file_location, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    img_pil = Image.open(file_location).convert("RGB")
    
    # Tìm kiếm trong FAISS index
    labels, distances = frs.search(img_pil, k=1)  # k = 5 ví dụ
    # Xóa file tạm nếu muốn
    os.remove(file_location)
    
    if labels:
        results = [{"label": lbl, "distance": float(dist)} for lbl, dist in zip(labels, distances)]
        return JSONResponse(content={"results": results}, status_code=200)
    else:
        return JSONResponse(content={"message": "Không tìm thấy khuôn mặt"}, status_code=404)

