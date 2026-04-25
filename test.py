import os

from src.utils import print_single_metric
import torch
from src.ModelOperator import ModelOperator
from src.dataset import CcData
from torch.utils.data import DataLoader
from evaluation.Evaluator import Evaluator
from config.settings import DEVICE

# ------------------
TRAIN_MODEL = False
DATA_DIR = '/mnt/d/nuoqi/Color-Constancy-PCC/dataset/purev3/'
BATCH_SIZE = 1
NUM_WORKERS = 12
TEST_FOLDS = [0]
MODEL_PATHS = {
    0: '/mnt/d/nuoqi/log/purev3/fold_0_-23-2-45/model_cc_b1.pth',
}
# ------------------


def main():

    evaluator = Evaluator()
    model = ModelOperator()

    print(f'Testing dataset: {DATA_DIR}')

    for num_fold in TEST_FOLDS:
        fold_evaluator = Evaluator()
        data_test = CcData(DATA_DIR, train=TRAIN_MODEL, fold_num=num_fold)
        test_loader = DataLoader(data_test, batch_size=BATCH_SIZE,
                                 shuffle=False, num_workers=NUM_WORKERS, drop_last=False)

        path_to_pretrained = MODEL_PATHS[num_fold]
        if not os.path.exists(path_to_pretrained):
            raise FileNotFoundError(f'Model checkpoint not found: {path_to_pretrained}')

        print(f'Fold {num_fold} model: {path_to_pretrained}')
        print(f'Fold {num_fold} test samples: {len(data_test)}')
        model.load_model(path_to_pretrained)
        model.evaluation_mode()
        print('=========Testing!========')
        with torch.no_grad():
            for img, illu in test_loader:
                img, illu = img.to(DEVICE), illu.to(DEVICE)
                pred = model.predict(img)
                loss = model.get_loss(pred, illu).item()
                fold_evaluator.add_error(loss)
                evaluator.add_error(loss)

        metrics = fold_evaluator.compute_metrics()
        print(f'---The fold_{num_fold} error---')
        print_single_metric(metrics)
    print('*****************')
    metrics = evaluator.compute_metrics()
    print('\t\t---Total error---')
    print_single_metric(metrics)


if __name__ == '__main__':

    main()
