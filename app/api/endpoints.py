import logging
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, status
from app.services.pipeline_service import DiseaseRecognitionPipeline

logger = logging.getLogger(__name__)

router = APIRouter()

# 全局单例 Pipeline
# 注意: 模型加载耗时较长，会在应用启动或首次请求时初始化
# 更好的做法是在 main.py 的 startup event 中初始化，这里为简化直接实例化
try:
    pipeline = DiseaseRecognitionPipeline()
except Exception as e:
    logger.error(f"Pipeline 初始化失败: {e}")
    pipeline = None


@router.post("/api/v1/predict", summary="上传图片进行病害识别")
async def predict(
        file: UploadFile = File(..., description="上传的图片文件"),
        project_name: str = Form(..., description="所属项目名称")
):
    """
    接收图片，执行全流程病害识别 (YOLO -> Crack/SAM -> SpatialLogic -> Report)。
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model pipeline is not initialized."
        )

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is missing."
        )

    logger.info(f"收到预测请求: Project={project_name}, File={file.filename}")

    try:
        # 读取文件内容
        content = await file.read()

        # 调用 Pipeline
        result = await pipeline.process(project_name, content, file.filename)

        if result["status"] == "error":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result.get("message", "Unknown error in pipeline")
            )

        return result

    except Exception as e:
        logger.error(f"API 处理异常: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )