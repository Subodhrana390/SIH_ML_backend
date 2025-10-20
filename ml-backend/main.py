from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from schemas.input_schema import RFInput,LSTMInput
from services.randomforest_service import predict_rf
from services.xgboost_service import predict_xgb
from services.cnn_service import predict_cnn
from services.lstm_service import predict_lstm

app = FastAPI(title="Rockfall Prediction API", version="1.0")

@app.post("/predict/randomforest")
def predict_randomforest(input_data: RFInput):
    result = predict_rf(input_data.dict())
    return {"model": "RandomForest", "prediction": result}

@app.post("/predict/xgboost")
def predict_xgboost_route(input_data: RFInput):
    features = list(input_data.dict().values())
    result = predict_xgb(features)
    return {"model": "XGBoost", "prediction": result}

@app.post("/predict/cnn")
async def predict_cnn(file: UploadFile = File(...)):
    try:
        image = Image.open(file.file).convert("RGB")
        result = predict_cnn(image)
        return JSONResponse({
            "filename": file.filename,
            **result
        })
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    
@app.post("/predict/lstm")
async def predict_lstm(input_data: LSTMInput):
    try:
        result = predict_lstm(input_data.data)
        return JSONResponse(result)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)