import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ThinFileHandler:
    """
    Special handler for customers with limited credit history
    Implements alternative scoring methods for financial inclusion
    """
    
    def __init__(self):
        self.alternative_features = [
            'income_stability',  # Income consistency over time
            'banking_behavior',  # Transaction patterns
            'digital_footprint',  # Online behavior (if available)
            'utility_payments',  # Alternative payment history
            'employment_stability',  # Job tenure
            'education_level',  # Educational background
            'age_group',  # Demographic grouping
            'geographic_risk'  # Location-based risk
        ]
        
    def detect_thin_file(self, df):
        """Identify customers with limited credit history"""
        thin_file_indicators = []
        
        # Check for missing traditional credit data
        if 'credit_history_length' in df.columns:
            thin_file = df['credit_history_length'].isna() | (df['credit_history_length'] < 12)
            thin_file_indicators.append(thin_file)
        
        # Check for limited credit accounts
        if 'num_credit_accounts' in df.columns:
            thin_file = df['num_credit_accounts'] < 2
            thin_file_indicators.append(thin_file)
        
        # Check for no credit score
        if 'credit_score' in df.columns:
            thin_file = df['credit_score'].isna()
            thin_file_indicators.append(thin_file)
        
        if thin_file_indicators:
            return pd.concat(thin_file_indicators, axis=1).any(axis=1)
        else:
            # If no traditional credit data, assume all are thin file
            return pd.Series([True] * len(df), index=df.index)
    
    def generate_alternative_features(self, df):
        """
        Generate alternative features for thin-file customers
        This enables fair access to credit
        """
        df_copy = df.copy()
        
        # Income stability (variance over time if multiple records exist)
        if 'income' in df_copy.columns and 'income_history' in df_copy.columns:
            df_copy['income_stability'] = 1 / (1 + df_copy['income_history'].std())
        else:
            # Proxy using age and occupation
            df_copy['income_stability'] = 0.5  # Default middle value
        
        # Banking behavior proxy
        if 'transaction_volume' in df_copy.columns:
            df_copy['banking_behavior'] = df_copy['transaction_volume'] / df_copy['transaction_volume'].max()
        else:
            # Use savings rate as proxy
            df_copy['banking_behavior'] = df_copy.get('savings_rate', 0.1)
        
        # Digital footprint (if available)
        df_copy['digital_footprint'] = df_copy.get('online_activity_score', 0.5)
        
        # Utility payments as alternative credit history
        if 'utility_payment_history' in df_copy.columns:
            df_copy['utility_payments'] = df_copy['utility_payment_history']
        else:
            df_copy['utility_payments'] = 0.7  # Assume decent payment history
        
        # Employment stability
        if 'employment_years' in df_copy.columns:
            df_copy['employment_stability'] = np.clip(df_copy['employment_years'] / 10, 0, 1)
        else:
            df_copy['employment_stability'] = 0.5
        
        # Age grouping for demographic risk
        if 'age' in df_copy.columns:
            df_copy['age_group'] = pd.cut(df_copy['age'], 
                                         bins=[0, 25, 35, 50, 100], 
                                         labels=[0.3, 0.5, 0.7, 0.6]).astype(float)
        
        # Geographic risk (if location data available)
        df_copy['geographic_risk'] = df_copy.get('location_risk_score', 0.5)
        
        return df_copy
    
    def ensemble_scoring(self, traditional_score, alternative_score, is_thin_file):
        """
        Combine traditional and alternative scores based on file type
        Thin-file customers get higher weight on alternative features
        """
        if is_thin_file:
            # For thin-file: 70% alternative, 30% traditional
            final_score = 0.7 * alternative_score + 0.3 * traditional_score
        else:
            # For thick-file: 80% traditional, 20% alternative
            final_score = 0.8 * traditional_score + 0.2 * alternative_score
        
        return np.clip(final_score, 0, 1)

class CreditRiskModel:
    def __init__(self):
        self.credit_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            class_weight='balanced'
        )
        self.fraud_model = IsolationForest(
            contamination=0.1,
            random_state=42
        )
        self.thin_file_handler = ThinFileHandler()
        self.scaler = StandardScaler()
        self.feature_importance = None
        
    def prepare_features(self, df):
        """Prepare and engineer features for modeling"""
        df_processed = df.copy()
        
        # Handle missing values
        df_processed = df_processed.fillna({
            'income': df_processed['income'].median() if 'income' in df_processed else 0,
            'existing_debt': 0,
            'credit_history_length': 0
        })
        
        # Feature engineering
        if 'income' in df_processed and 'existing_debt' in df_processed:
            # Debt-to-income ratio
            df_processed['debt_to_income'] = df_processed['existing_debt'] / (df_processed['income'] + 1)
            
            # Payment capacity
            df_processed['payment_capacity'] = (df_processed['income'] - df_processed['existing_debt']) / df_processed['income']
        
        if 'loan_amount' in df_processed and 'income' in df_processed:
            # Loan-to-income ratio
            df_processed['loan_to_income'] = df_processed['loan_amount'] / (df_processed['income'] + 1)
        
        if 'age' in df_processed and 'credit_history_length' in df_processed:
            # Credit history ratio
            df_processed['credit_history_ratio'] = df_processed['credit_history_length'] / df_processed['age']
        
        # Generate alternative features for thin-file customers
        df_processed = self.thin_file_handler.generate_alternative_features(df_processed)
        
        # Select features for modeling
        feature_cols = [
            'age', 'income', 'credit_history_length', 'loan_amount', 
            'existing_debt', 'debt_to_income', 'payment_capacity',
            'loan_to_income', 'credit_history_ratio',
            'income_stability', 'banking_behavior', 'digital_footprint',
            'utility_payments', 'employment_stability', 'geographic_risk'
        ]
        
        # Keep only existing columns
        available_features = [col for col in feature_cols if col in df_processed.columns]
        
        return df_processed[available_features], df_processed
    
    def create_target(self, df):
        """Create target variable for credit risk"""
        # Credit risk: 1 if high risk, 0 if low risk
        # Using multiple indicators for better accuracy
        high_risk_indicators = []
        
        if 'existing_debt' in df and 'income' in df:
            # Debt-to-income ratio > 40% is high risk
            high_risk_indicators.append((df['existing_debt'] / (df['income'] + 1) > 0.4).astype(int))
        
        if 'credit_history_length' in df:
            # Short credit history increases risk
            high_risk_indicators.append((df['credit_history_length'] < 12).astype(int))
        
        if 'age' in df and 'income' in df:
            # Low income relative to age
            high_risk_indicators.append((df['income'] < df['age'] * 500).astype(int))
        
        if high_risk_indicators:
            # Combine indicators (any 2 or more indicators make high risk)
            risk_sum = sum(high_risk_indicators)
            return (risk_sum >= 2).astype(int)
        else:
            # Default rule if no indicators available
            return (df['existing_debt'] / (df['income'] + 1) > 0.3).astype(int) if 'existing_debt' in df else pd.Series([0] * len(df))
    
    def train(self, df):
        """Train both credit risk and fraud detection models"""
        logger.info(f"Training models on dataset with {len(df)} records")
        
        # Prepare features
        X, df_processed = self.prepare_features(df)
        
        # Create target for credit risk
        y_credit = self.create_target(df_processed)
        
        # Train credit risk model
        X_scaled = self.scaler.fit_transform(X)
        self.credit_model.fit(X_scaled, y_credit)
        
        # Get feature importance
        self.feature_importance = dict(zip(X.columns, self.credit_model.feature_importances_))
        
        # Train fraud detection model (unsupervised)
        self.fraud_model.fit(X_scaled)
        
        logger.info("Model training completed successfully")
        return True
    
    def predict(self, df):
        """Make predictions for new customers"""
        logger.info(f"Making predictions for {len(df)} customers")
        
        # Prepare features
        X, df_processed = self.prepare_features(df)
        X_scaled = self.scaler.transform(X)
        
        # Detect thin-file customers
        is_thin_file = self.thin_file_handler.detect_thin_file(df_processed)
        
        # Credit risk predictions
        credit_risk_proba = self.credit_model.predict_proba(X_scaled)[:, 1]
        credit_risk_binary = self.credit_model.predict(X_scaled)
        
        # Fraud detection
        fraud_scores = self.fraud_model.decision_function(X_scaled)
        fraud_predictions = self.fraud_model.predict(X_scaled)
        # IsolationForest: -1 for anomalies (fraud), 1 for normal
        is_fraud = (fraud_predictions == -1)
        
        # Generate alternative scores for thin-file customers
        # This is a simplified alternative model using different features
        alternative_scores = []
        for idx, row in df_processed.iterrows():
            if is_thin_file.iloc[idx]:
                # Alternative scoring for thin-file
                score = (
                    row.get('income_stability', 0.5) * 0.3 +
                    row.get('banking_behavior', 0.5) * 0.2 +
                    row.get('utility_payments', 0.5) * 0.2 +
                    row.get('employment_stability', 0.5) * 0.15 +
                    row.get('geographic_risk', 0.5) * 0.15
                )
                alternative_scores.append(score)
            else:
                alternative_scores.append(credit_risk_proba[idx])
        
        # Ensemble scoring for final risk
        final_risk_scores = []
        for i, (is_thin, trad_score, alt_score) in enumerate(zip(is_thin_file, credit_risk_proba, alternative_scores)):
            final_score = self.thin_file_handler.ensemble_scoring(trad_score, alt_score, is_thin)
            final_risk_scores.append(final_score)
        
        # Prepare results
        results = pd.DataFrame({
            'customer_id': df_processed.index if hasattr(df_processed, 'index') else range(len(df_processed)),
            'credit_risk_score': credit_risk_proba,
            'credit_risk_binary': credit_risk_binary,
            'fraud_risk_score': 1 - (fraud_scores + 0.5) / 2,  # Normalize to 0-1
            'is_fraud_risk': is_fraud,
            'is_thin_file': is_thin_file,
            'alternative_score': alternative_scores,
            'final_risk_score': final_risk_scores
        })
        
        # Add risk categories
        results['risk_category'] = pd.cut(
            results['final_risk_score'],
            bins=[0, 0.3, 0.6, 1.0],
            labels=['Low Risk', 'Medium Risk', 'High Risk']
        )
        
        # Add color coding for UI
        results['color_code'] = results['risk_category'].map({
            'Low Risk': 'success',      # Green
            'Medium Risk': 'warning',    # Yellow
            'High Risk': 'danger'        # Red
        })
        
        logger.info(f"Predictions completed. Found {sum(is_fraud)} potential fraud cases")
        logger.info(f"Thin-file customers: {sum(is_thin_file)}")
        
        return results
    
    def save_models(self, path='data/models/'):
        """Save trained models"""
        import os
        os.makedirs(path, exist_ok=True)
        joblib.dump(self.credit_model, f'{path}credit_model.pkl')
        joblib.dump(self.fraud_model, f'{path}fraud_model.pkl')
        joblib.dump(self.scaler, f'{path}scaler.pkl')
        logger.info(f"Models saved to {path}")
    
    def load_models(self, path='data/models/'):
        """Load trained models"""
        self.credit_model = joblib.load(f'{path}credit_model.pkl')
        self.fraud_model = joblib.load(f'{path}fraud_model.pkl')
        self.scaler = joblib.load(f'{path}scaler.pkl')
        logger.info(f"Models loaded from {path}")