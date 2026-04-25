import torch
from config.settings import DEVICE
from src.ModelBase import ModelBase
from src.PCC import JosaPcc


class ModelOperator(ModelBase):
    """ Abstract of predict and optimize of DNN model, which inherited from ModelBase"""
    def __init__(self):
        super().__init__()
        
        # 1. 先实例化模型，先不要 .to(DEVICE)
        model = JosaPcc()
        
        # 2. 多卡显式指定逻辑
        device_ids = [0,1]  # 你想要使用的卡号列表
        
        if torch.cuda.is_available() and torch.cuda.device_count() > 1:
            visible_gpus = torch.cuda.device_count()
            
            # 安全检查
            if visible_gpus <= max(device_ids):
                raise RuntimeError(
                    f"Requested GPUs {device_ids}, but only {visible_gpus} CUDA device(s) are visible. "
                    "Please set CUDA_VISIBLE_DEVICES correctly."
                )
            
            # 获取主卡 (通常是 cuda:0)
            primary_device = torch.device(f'cuda:{device_ids[0]}')
            
            # 开启多卡并行
            self._network = torch.nn.DataParallel(
                model, 
                device_ids=device_ids, 
                output_device=device_ids[0]
            ).to(primary_device)
            
            print(f"🔥 [Info] DataParallel enabled! Using GPUs: {device_ids}\n")
        else:
            # 单卡或 CPU 时的回退逻辑
            self._network = model.to(DEVICE)
            print("⚠️ [Info] Using single GPU or CPU.\n")

    def predict(self, img):
        return self._network(img)

    def optimize(self, img, label):
        self._optimizer.zero_grad()
        pred = self.predict(img)

        loss = self.get_loss(pred, label)
        loss.backward()
        self._optimizer.step()

        return loss.item()