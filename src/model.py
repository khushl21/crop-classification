from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import numpy as np

class CropClassifier:
    def __init__(self, use_gpu=True):
        self.use_gpu = use_gpu
        self.model = None
        
    def init_model(self, n_estimators=100, max_depth=None):
        # Configure for Random Forest behavior using XGBoost (Bagging)
        # num_parallel_tree > 1 enables Random Forest within XGBoost
        
        if self.use_gpu:
            tree_method = 'hist'
            device = 'cuda'
        else:
            tree_method = 'hist'
            device = 'cpu'
            
        self.model = XGBClassifier(
            # RF parameters
            booster='gbtree',
            subsample=0.8,
            colsample_bytree=0.8,
            num_parallel_tree=n_estimators, # Trees per round (RF style)
            n_estimators=1, # 1 round
            learning_rate=1, # No boosting
            max_depth=max_depth,
            
            # GPU
            tree_method=tree_method,
            device=device,
            
            # Application
            objective='multi:softmax',
            num_class=3, # 0, 1, 2
            n_jobs=-1
        )
        
    def train(self, X, y, class_weight='balanced'):
        print("Starting training on shape:", X.shape)
        
        # Compute Sample Weights to handle class imbalance (Critical for Rice)
        from sklearn.utils.class_weight import compute_sample_weight
        
        cw_str = class_weight if isinstance(class_weight, str) else "Custom Dict"
        print(f"Computing sample weights (Mode: {cw_str})...")
        
        # compute_sample_weight handles both "balanced" string and dict {0:1, 1:10}
        weights = compute_sample_weight(class_weight=class_weight, y=y)
        
        # Verify classes
        classes, counts = np.unique(y, return_counts=True)
        print(f"Class counts in batch: {dict(zip(classes, counts))}")
        
        self.model.fit(X, y, sample_weight=weights)
        print("Training complete.")
        
    def predict(self, X):
        return self.model.predict(X)
        
    def save(self, path):
        joblib.dump(self.model, path)
        
    def load(self, path):
        self.model = joblib.load(path)
