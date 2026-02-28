from langchain_ollama import ChatOllama
import base64
from langchain_core.messages import HumanMessage

class VisionAnalyzer:
    """Handles multimodal image description using LangChain Ollama."""
    
    def __init__(self, model_name: str = "llava", temperature: float = 0.0):
        # Initializing ChatOllama for vision tasks
        self.llm = ChatOllama(model=model_name, temperature=temperature)

    def _encode_image(self, image_path: str) -> str:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode("utf-8")

    def describe_image(self, image_path: str) -> str:
        try:
            image_b64 = self._encode_image(image_path)
            message = HumanMessage(
                content=[
                    {
                        "type": "text", 
                        "text": "You are a data analyst. Describe this chart or image in detail. Extract any data points, percentages, numbers, or labels you see. Be concise but thorough."
                    },
                    {
                        "type": "image_url", 
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}
                    }
                ]
            )
            response = self.llm.invoke([message])
            return str(response.content)
        except Exception as e:
            print(f"Error describing image {image_path}: {e}")
            return "[Image description extraction failed]"