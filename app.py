from contextlib import asynccontextmanager

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from uvicorn import run as app_run

from src.constants import APP_HOST, APP_PORT
from src.logger import logging
from src.pipline.prediction_pipeline import VehicleData, VehicleDataClassifier


@asynccontextmanager
async def lifespan(app: FastAPI):
    # runs ONCE at startup: download the model from S3 and keep it in memory
    classifier = VehicleDataClassifier()
    classifier.load()
    app.state.classifier = classifier
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/health")
def health(request: Request):
    """For Docker / load balancers: is the app up and is the model loaded?"""
    return {"status": "ok", "model_loaded": request.app.state.classifier.estimator.loaded_model is not None}


@app.get("/")
def index(request: Request):
    """Show the empty form."""
    return templates.TemplateResponse(request, "vehicledata.html", {"context": None})


@app.post("/")
def predict_route(
    request: Request,
    Gender: int = Form(..., ge=0, le=1),
    Age: int = Form(..., ge=18, le=100),
    Driving_License: int = Form(..., ge=0, le=1),
    Region_Code: float = Form(..., ge=0),
    Previously_Insured: int = Form(..., ge=0, le=1),
    Annual_Premium: float = Form(..., ge=0),
    Policy_Sales_Channel: float = Form(..., ge=0),
    Vintage: int = Form(..., ge=0),
    Vehicle_Age_lt_1_Year: int = Form(..., ge=0, le=1),
    Vehicle_Age_gt_2_Years: int = Form(..., ge=0, le=1),
    Vehicle_Damage_Yes: int = Form(..., ge=0, le=1),
):
    """Read the form (typed + checked), predict, show the result on the same page."""
    try:
        vehicle_data = VehicleData(
            Gender=Gender, Age=Age, Driving_License=Driving_License, Region_Code=Region_Code,
            Previously_Insured=Previously_Insured, Annual_Premium=Annual_Premium,
            Policy_Sales_Channel=Policy_Sales_Channel, Vintage=Vintage,
            Vehicle_Age_lt_1_Year=Vehicle_Age_lt_1_Year,
            Vehicle_Age_gt_2_Years=Vehicle_Age_gt_2_Years,
            Vehicle_Damage_Yes=Vehicle_Damage_Yes,
        )
        df = vehicle_data.get_vehicle_input_data_frame()
        value = request.app.state.classifier.predict(df)[0]     # [0] = the only row
        status = "Response-Yes" if value == 1 else "Response-No"
        logging.info(f"Prediction: {status}")
        return templates.TemplateResponse(request, "vehicledata.html", {"context": status})
    except Exception:
        logging.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed")


if __name__ == "__main__":
    app_run(app, host=APP_HOST, port=APP_PORT)
    