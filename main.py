from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import engine

app = FastAPI(title="UniHome AI Recommendation Service")

class RoomData(BaseModel):
    id: int
    price: float
    area: float
    amenity_score: int # Tổng số tiện nghi có sẵn
    security_score: int # Tổng số tính năng an ninh

class RecommendRequest(BaseModel):
    current_room_id: int
    rooms: List[RoomData]

@app.get("/")
def read_root():
    return {"message": "UniHome AI Service is running!"}

@app.post("/recommend")
def get_recommendations(request: RecommendRequest):
    """
    API tiếp nhận yêu cầu gợi ý từ .NET Backend.
    """
    try:
        # Chuyển dữ liệu từ Request thành list củ dict cho pandas
        all_rooms = [room.dict() for room in request.rooms]
        
        # Gọi engine xử lý AI
        recommendations = engine.calculate_similarity(request.current_room_id, all_rooms)
        
        return {
            "current_room_id": request.current_room_id,
            "recommendations": recommendations
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
