import pandas as pd
import numpy as np
import re
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import xgboost as xgb
from lightgbm import LGBMRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

class AdvancedProductPricing:
    def _init_(self):
        self.text_vectorizer = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.models = {}
        
    def extract_advanced_features(self, df):
        """Comprehensive feature extraction from catalog_content"""
        features = pd.DataFrame()
        
        # 1. Text Pattern Extraction
        # Item Name parsing
        features['product_name'] = df['catalog_content'].str.extract(r'Item Name:\s*([^,]+)')
        features['brand'] = features['product_name'].str.split().str[0]  # First word as brand
        
        # 2. Quantity and Pack Extraction with enhanced patterns
        # Extract quantity and unit
        quantity_pattern = r'(\d+\.?\d*)\s*(Ounce|Oz|Fl Oz|Pound|Lb|Gram|G|Kg|Ml|Liter)'
        matches = df['catalog_content'].str.extract(quantity_pattern)
        features['quantity'] = pd.to_numeric(matches[0], errors='coerce').fillna(1)
        features['unit'] = matches[1].fillna('Unknown')
        
        # Extract pack size with multiple pattern matching
        pack_patterns = [
            r'Pack of\s*(\d+)',
            r'(\d+)\s*pack',
            r'(\d+)\s*ct',
            r'(\d+)\s*count'
        ]
        
        features['pack_size'] = 1  # default to 1
        for pattern in pack_patterns:
            pack_match = df['catalog_content'].str.extract(pattern)
            if not pack_match.isna().all():
                features['pack_size'] = features['pack_size'].combine_first(
                    pd.to_numeric(pack_match[0], errors='coerce').fillna(1)
                )
        
        # 3. Value extraction (total quantity)
        value_match = df['catalog_content'].str.extract(r'Value:\s*(\d+\.?\d*)')
        features['total_quantity'] = pd.to_numeric(value_match[0], errors='coerce')
        
        # If total_quantity is NaN, calculate from quantity and pack_size
        features['total_quantity'] = features['total_quantity'].fillna(
            features['quantity'] * features['pack_size']
        )
        
        # 4. Text-based features
        features['text_length'] = df['catalog_content'].str.len()
        features['word_count'] = df['catalog_content'].str.split().str.len()
        
        # 5. Product type categorization
        product_types = ['Sauce', 'Spice', 'Food', 'Drink', 'Cleaner', 'Tool', 'Electronic']
        for p_type in product_types:
            features[f'is_{p_type.lower()}'] = df['catalog_content'].str.contains(
                p_type, case=False, na=False
            ).astype(int)
        
        # 6. Premium indicators
        premium_indicators = ['Premium', 'Organic', 'Natural', 'Gourmet', 'Artisanal']
        for indicator in premium_indicators:
            features[f'is_{indicator.lower()}'] = df['catalog_content'].str.contains(
                indicator, case=False, na=False
            ).astype(int)
        
        return features
    
    def create_interaction_features(self, features):
        """Create meaningful interaction features"""
        # Price per unit calculations
        features['price_per_unit'] = features['total_quantity'] / features['pack_size']
        
        # Size categories
        features['is_bulk'] = (features['pack_size'] > 1).astype(int)
        features['is_large_quantity'] = (features['total_quantity'] > 50).astype(int)
        
        # Brand-product combinations
        features['brand_product'] = features['brand'] + '' + features['product_name'].str.split().str[1:3].str.join('')
        
        return features
    
    def preprocess_features(self, features, is_training=True):
        """Preprocess all features for modeling"""
        # Handle categorical variables
        categorical_cols = ['brand', 'unit', 'brand_product']
        
        for col in categorical_cols:
            if col in features.columns:
                if is_training:
                    self.label_encoders[col] = LabelEncoder()
                    features[col] = self.label_encoders[col].fit_transform(features[col].astype(str))
                else:
                    features[col] = self.label_encoders[col].transform(features[col].astype(str))
        
        # Handle text features with TF-IDF
        if 'product_name' in features.columns:
            if is_training:
                self.text_vectorizer = TfidfVectorizer(
                    max_features=1000,
                    stop_words='english',
                    ngram_range=(1, 2)
                )
                text_features = self.text_vectorizer.fit_transform(features['product_name'].fillna(''))
            else:
                text_features = self.text_vectorizer.transform(features['product_name'].fillna(''))
        
        # Select numerical features for scaling
        numerical_cols = ['quantity', 'pack_size', 'total_quantity', 'text_length', 'word_count', 'price_per_unit']
        numerical_cols = [col for col in numerical_cols if col in features.columns]
        
        if numerical_cols:
            if is_training:
                features[numerical_cols] = self.scaler.fit_transform(features[numerical_cols])
            else:
                features[numerical_cols] = self.scaler.transform(features[numerical_cols])
        
        # Combine all features
        feature_columns = [col for col in features.columns if col not in ['product_name', 'brand_product']]
        final_features = features[feature_columns].copy()
        
        # Add text features if available
        if hasattr(self, 'text_vectorizer') and self.text_vectorizer is not None:
            text_df = pd.DataFrame(text_features.toarray(), 
                                 columns=[f'tfidf_{i}' for i in range(text_features.shape[1])])
            final_features = pd.concat([final_features.reset_index(drop=True), 
                                      text_df.reset_index(drop=True)], axis=1)
        
        return final_features
    
    def build_ensemble_model(self):
        """Build optimized ensemble model"""
        # Base models
        xgb_model = xgb.XGBRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            n_jobs=-1
        )
        
        lgb_model = LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            max_depth=7,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            n_jobs=-1
        )
        
        # Ensemble stacking
        from sklearn.linear_model import Ridge
        ensemble = StackingRegressor(
            estimators=[
                ('xgb', xgb_model),
                ('lgb', lgb_model)
            ],
            final_estimator=Ridge(alpha=1.0),
            cv=5
        )
        
        return ensemble
    
    def train(self, train_df):
        """Train the complete model pipeline"""
        print("Extracting features...")
        features = self.extract_advanced_features(train_df)
        features = self.create_interaction_features(features)
        
        print("Preprocessing features...")
        X_processed = self.preprocess_features(features, is_training=True)
        y = train_df['price'].values
        
        print("Training ensemble model...")
        self.model = self.build_ensemble_model()
        self.model.fit(X_processed, y)
        
        # Feature importance analysis
        if hasattr(self.model.estimators_[0], 'feature_importances_'):
            importances = self.model.estimators_[0].feature_importances_
            feature_names = X_processed.columns
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            print("\nTop 10 Most Important Features:")
            print(importance_df.head(10))
        
        return self
    
    def predict(self, test_df):
        """Generate predictions"""
        print("Processing test data...")
        features = self.extract_advanced_features(test_df)
        features = self.create_interaction_features(features)
        X_processed = self.preprocess_features(features, is_training=False)
        
        print("Generating predictions...")
        predictions = self.model.predict(X_processed)
        
        # Ensure positive prices and handle outliers
        predictions = np.maximum(predictions, 0.1)
        
        return predictions

# Main execution pipeline
def main():
    # Load data (you'll need to replace this with actual data loading)
    train_df = pd.read_csv('dataset/train.csv')
    test_df = pd.read_csv('dataset/test.csv')
    
    # Initialize and train model
    pricing_model = AdvancedProductPricing()
    pricing_model.train(train_df)
    
    # Generate predictions
    predictions = pricing_model.predict(test_df)
    
    # Create submission
    submission = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': predictions
    })
    
    submission.to_csv('test_out.csv', index=False)
    print("Submission file created!")
    
    # Model performance estimation (if we had validation set)
    print(f"Predicted price range: ${predictions.min():.2f} - ${predictions.max():.2f}")
    print(f"Average predicted price: ${predictions.mean():.2f}")
if __name__ == "__main__":
    main()