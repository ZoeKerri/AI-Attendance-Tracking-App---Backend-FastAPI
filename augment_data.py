import os
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import faiss
import cv2
import insightface

class FaceRecognitionSystem:
    def __init__(self, model_name='buffalo_l', ctx_id=-1):
        # Initialize InsightFace model
        self.model = insightface.app.FaceAnalysis(name=model_name)
        self.model.prepare(ctx_id=ctx_id)  # ctx_id=0 GPU, -1 CPU

        self.all_embeddings = []
        self.all_labels = []
        self.index = None

    #xài insightface để lấy vector đặc trưng
    def get_embedding(self, img_pil):
        img_cv2 = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
        faces = self.model.get(img_cv2)
        if len(faces) == 0:
            return None
        return faces[0].embedding.astype('float32')  # 512D

    #tăng cường dữ liệu
    def augment_image(self, img_pil):
        augmented = [img_pil]  # ảnh gốc
        w, h = img_pil.size
        img_np = np.array(img_pil)

        # xoay ±15, ±25, ±35, ±45
        for angle in [15, 25, 35, 45]:
            for dir in [-1,1]:
                M = cv2.getRotationMatrix2D((w//2, h//2), angle*dir, 1)
                rotated = cv2.warpAffine(img_np, M, (w, h))
                augmented.append(Image.fromarray(rotated))

        # blur + tăng giảm sáng
        for blur_radius in [1,3,5]:
            blurred = img_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            augmented.append(blurred)
            for factor in np.arange(0.6, 1.41, 0.1):
                if abs(factor-1.0)<0.01:
                    continue
                bright = ImageEnhance.Brightness(blurred).enhance(factor)
                augmented.append(bright)

        for factor in np.arange(0.6, 1.41, 0.1):
            if abs(factor-1.0)<0.01:
                continue
            bright = ImageEnhance.Brightness(img_pil).enhance(factor)
            augmented.append(bright)

        return augmented

    #hàm này dùng cho lấy dữ liệu vector đặc trưng từ 1 ảnh gửi từ flutter qua
    def add_new_user(self, img_pil, person_name):
        new_embeddings = []
        new_labels = []
        augmented_imgs = self.augment_image(img_pil)
        for aug_img in augmented_imgs:
            emb = self.get_embedding(aug_img)
            if emb is not None:
                new_embeddings.append(emb)
                new_labels.append(person_name)
        return new_embeddings, new_labels
    
    def add_to_index(self, new_embeddings, new_labels):
        # thêm vector mới vào index
        if len(new_embeddings) == 0:
            print("Không có vector mới để thêm")
            return
        
        self.index.add(np.array(new_embeddings).astype('float32'))
        self.all_labels.extend(new_labels)

        self.save_index()

    #build dữ liệu nếu có sẵn - đã chạy rồi k cần chạy lại
    def _build_index(self, data_root):
        for person_name in os.listdir(data_root):
            person_path = os.path.join(data_root, person_name)
            if not os.path.isdir(person_path):
                continue
            for img_name in os.listdir(person_path):
                if not img_name.lower().endswith(('.png','.jpg','.jpeg')):
                    continue
                img_path = os.path.join(person_path, img_name)
                img_pil = Image.open(img_path).convert("RGB")
                augmented_imgs = self.augment_image(img_pil)
                for aug_img in augmented_imgs:
                    emb = self.get_embedding(aug_img)
                    if emb is not None:
                        self.all_embeddings.append(emb)
                        self.all_labels.append(person_name)

        self.all_embeddings = np.array(self.all_embeddings).astype('float32')
        d = self.all_embeddings.shape[1]
        self.index = faiss.IndexFlatL2(d)
        self.index.add(self.all_embeddings)
        print(f"Số vector đã thêm: {self.index.ntotal}")

    #tìm ảnh 
    def search(self, query_img_pil, k=5):
        query_emb = self.get_embedding(query_img_pil)
        if query_emb is None:
            return [], []
        D, I = self.index.search(np.array([query_emb]), k)#phép searh trong faiss cần mảng hai chiều [[]] nên cần convert sang
        labels = [self.all_labels[idx] for idx in I[0] if idx != -1]
        distances = [D[0][i] for i in range(len(labels))]
        return labels, distances

    
    def save_index(self, index_file="face_index.faiss", labels_file="labels.npy"):
        faiss.write_index(self.index, index_file)
        np.save(labels_file, np.array(self.all_labels))

    def load_index(self, index_file="face_index.faiss", labels_file="labels.npy"):
        self.index = faiss.read_index(index_file)
        self.all_labels = np.load(labels_file, allow_pickle=True).tolist()

if __name__ == "__main__":
    frs = FaceRecognitionSystem()
    
    # data_root = "data_training"
    # print("Bắt đầu build index từ dữ liệu...")
    # frs._build_index(data_root)
    
    # frs.save_index()
    # print("Index và nhãn đã được lưu!")

    frs.load_index()

    #Test tìm kiếm với một ảnh
    test_img_path = "ngân.jpg"  
    test_img = Image.open(test_img_path).convert("RGB")
    
    labels, distances = frs.search(test_img, k=5)
    print("Kết quả tìm kiếm:")
    for lbl, dist in zip(labels, distances):
        print(f"Nhãn: {lbl}, Khoảng cách: {dist:.4f}")
