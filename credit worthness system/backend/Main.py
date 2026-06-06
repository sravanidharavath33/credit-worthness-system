from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import os
from fastapi import UploadFile, File

app = FastAPI()

# Enable CORS (optional but good practice)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static folder
app.mount("/static", StaticFiles(directory="backend/static"), name="static")

# Setup templates
templates = Jinja2Templates(directory="backend/templates")


# ===============================
# Login Page (Home)
# ===============================
@app.get("/", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse(request=request, name="login.html")


# ===============================
# Login POST
# ===============================
@app.post("/login", response_class=HTMLResponse)
def login(request: Request, username: str = Form(...), password: str = Form(...)):

    # Simple demo authentication
    if username == "admin" and password == "admin":
        return RedirectResponse(url="/dashboard", status_code=303)

    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"error": "Invalid Username or Password"}
    )


# ===============================
# Dashboard Page
# ===============================
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="dashboard.html")


# ===============================
# Analyze Credit Risk
# ===============================
@app.post("/analyze", response_class=HTMLResponse)
def analyze(
    request: Request,
    income: float = Form(...),
    existing_debt: float = Form(...)
):

    if income <= 0:
        return templates.TemplateResponse(
            request=request,
            name="dashboard.html",
            context={
                "risk": "Invalid Income",
                "debt_ratio": "N/A"
            }
        )

    debt_ratio = existing_debt / income

    if debt_ratio < 0.3:
        risk = "Low Risk"
    elif debt_ratio < 0.6:
        risk = "Medium Risk"
    else:
        risk = "High Risk"

    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "risk": risk,
            "debt_ratio": round(debt_ratio, 2)
        }
    )
# ===============================
# Dataset Upload + Bulk Analysis
# ===============================
@app.post("/upload", response_class=HTMLResponse)
async def upload_dataset(request: Request, file: UploadFile = File(...)):

    try:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)

        # Save file
        with open(file_path, "wb") as f:
            f.write(await file.read())

        # Read dataset
        df = pd.read_csv(file_path)

        # Check required columns
        if "MonthlyIncome" not in df.columns or "DebtRatio" not in df.columns:
            return templates.TemplateResponse(
                "dashboard.html",
                {
                    "request": request,
                    "error": "Dataset must contain MonthlyIncome and DebtRatio columns"
                }
            )

        # Clean data
        df = df.dropna(subset=["MonthlyIncome", "DebtRatio"])
        df = df[df["MonthlyIncome"] > 0]

        # Create required fields
        df["income"] = df["MonthlyIncome"]
        df["existing_debt"] = df["DebtRatio"] * df["MonthlyIncome"]

        # Calculate DTI
        df["DTI"] = df["existing_debt"] / df["income"]

        # Risk classification
        def classify(dti):
            if dti < 0.3:
                return "Low"
            elif dti < 0.6:
                return "Medium"
            else:
                return "High"

        df["Risk"] = df["DTI"].apply(classify)

        # Summary
        summary = df["Risk"].value_counts().to_dict()

        return templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "summary": summary
            }
        )

    except Exception as e:
        return templates.TemplateResponse(
            "dashboard.html",
            {
                "request": request,
                "error": str(e)
            }
        )
