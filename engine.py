import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def calculate_similarity(current_room_id, all_rooms_data):
    """
    Tính toán độ tương đồng giữa các phòng trọ dựa trên các đặc điểm:
    Giá, Diện tích, Tiện nghi, An ninh.
    """
    df = pd.DataFrame(all_rooms_data)
    
    if df.empty or current_room_id not in df['id'].values:
        return []

    # Danh sách các cột thuộc tính dùng để so sánh
    # Ví dụ: price, area, amenity_score, security_score
    features = df[['price', 'area', 'amenity_score', 'security_score']]
    
    # Chuẩn hóa dữ liệu (đưa về khoảng 0-1 để so sánh công bằng)
    features_normalized = (features - features.min()) / (features.max() - features.min() + 1e-9)
    
    # Tính ma trận tương đồng Cosine
    sim_matrix = cosine_similarity(features_normalized)
    
    # Lấy index của phòng hiện tại
    idx = df[df['id'] == current_room_id].index[0]
    
    # Lấy điểm tương đồng của phòng hiện tại với tất cả các phòng khác
    sim_scores = list(enumerate(sim_matrix[idx]))
    
    # Sắp xếp giảm dần theo điểm tương đồng
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Lấy ra top 3 phòng giống nhất (bỏ qua chính nó ở vị trí đầu tiên)
    recommended_indices = [i[0] for i in sim_scores[1:4]]
    
    # Trả về danh sách ID và điểm số tương ứng
    results = []
    for i in sim_scores[1:4]:
        results.append({
            "id": int(df.iloc[i[0]]['id']),
            "score": round(float(i[1]) * 100, 2) # Chuyển sang %
        })
        
    return results
