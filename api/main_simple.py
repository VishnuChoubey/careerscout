from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="CareerScout API",
    description="AI-Powered Job Search Microservices Platform",
    version="1.0.0",
)

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "CareerScout API is running!", "status": "ok"}

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "CareerScout"}

@app.get("/docs")
async def docs():
    return {"documentation": "Visit http://localhost:8000/docs"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
