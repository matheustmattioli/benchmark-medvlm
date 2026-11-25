import enum


class ModelName(str, enum.Enum):
    # Medical CLIP encoders (used in encoder-swap experiments)
    BLIP = "Salesforce/blip2-opt-2.7b"
    MEDCLIP = "ZiyueWang/med-clip"
    BIOMEDCLIP = "BiomedCLIP-vit-bert-hf"
    MEDVLM = "JZPeterPan/MedVLM-R1"
    PUBMEDCLIP = "flaviagiammarino/pubmed-clip-rn50-224"
    # General-purpose small VLMs for comparison
    GRANITE_VISION = "ibm-granite/granite-vision-3.2-2b"
    QWEN2VL = "Qwen/Qwen2-VL-2B-Instruct"
    SMOLVLM = "HuggingFaceTB/SmolVLM2-2.2B-Instruct"
    # Medical-domain VLMs
    LLAVA_MED = "chaoyinshe/llava-med-v1.5-mistral-7b-hf"


class PEFTMethod(str, enum.Enum):
    LORA = "lora"
    ADALORA = "adalora"
    DORA = "dora"
    NONE = "none"


class DatasetName(str, enum.Enum):
    SLAKE = "mdwiratathya/SLAKE-vqa-english"
    VQA_MED = "simwit/vqa-med"
    PATH_VQA = "flaviagiammarino/path-vqa"
    VQA_RAD = "flaviagiammarino/vqa-rad"
    # Gastrointestinal endoscopy VQA
    KVASIR_VQA = "SimulaMet/Kvasir-VQA-x1"
    # Virtual union of all four datasets above
    COMBINED = "combined"
