import uvicorn
from common import Config
from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from models_def import ClassifyModel, CustomSummarizeModel

# 实例化并在全局加载模型（避免每次 API 请求时重复加载消耗资源）
classify_model = ClassifyModel(Config.BART_PATH, Config.CATEGORY_LIST)
classify_model.load_params("../finetuned/classify.pt")

summarize_model = CustomSummarizeModel(Config.BART_PATH)
summarize_model.load_params("../finetuned/summarize.pt")

app = FastAPI(debug=True)
# 挂载静态文件目录，用于服务前端 CSS/JS 文件
app.mount("/static", StaticFiles(directory="templates"), name="static")


# # 使用 Pydantic 定义请求数据体，确保传入的数据格式安全合法
class NewsClassifySummarizeRequest(BaseModel):
    content: str = Field(..., example="新闻内容")


# 定义返回数据体格式
class NewsClassifySummarizeResponse(BaseModel):
    category: str = Field(..., example="分类")
    summary: str = Field(..., example="摘要")


@app.get("/")
async def homepage():
    return FileResponse("templates/index.html")


@app.post("/news_classify_summarize")
async def submit(
        request: NewsClassifySummarizeRequest,
) -> NewsClassifySummarizeResponse:
    content = request.content
    # 调用模型推理逻辑获取分类
    category = classify_model.predict(content)
    # 调用模型推理逻辑获取摘要
    summary = summarize_model.predict(content)
    return NewsClassifySummarizeResponse(category=category, summary=summary)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8089)
