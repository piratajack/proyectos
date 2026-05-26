import pandas as pd
import numpy as np
import pandas_ta as ta
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import joblib
import os
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

EarlyStopping = keras.callbacks.EarlyStopping
ModelCheckpoint = keras.callbacks.ModelCheckpoint
ReduceLROnPlateau = keras.callbacks.ReduceLROnPlateau

print("="*70)
print("🤖 ENTRENAMIENTO RED NEURONAL MULTI-TIMEFRAME - 3 CLASES (NEUTRAL/ALCISTA/BAJISTA)")
print("="*70)

# =====================================================
# PARÁMETROS AJUSTABLES
# =====================================================
PIPS_THRESHOLD = 50      # Prueba con 400-600 para más ejemplos de movimientos fuertes
LOOKAHEAD_BARS = 5    # ~1 semana de 5min. Ajusta: 288=1 día, 5040≈1 mes
PIP_SIZE = 0.01              # Para XAUUSD/GOLD (2 decimales). Si tus datos usan 1 decimal → 0.1

# =====================================================
# 1. FUNCIÓN PARA PROCESAR CADA TEMPORALIDAD
# =====================================================

def process_df(file_path, tf_name):
    print(f"\n📊 Procesando {tf_name} desde {file_path}...")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ Archivo no encontrado: {file_path}")
    
    columnas = ['Date', 'Time', 'Open', 'High', 'Low', 'Close', 'Volume']
    df = pd.read_csv(file_path, names=columnas, header=None)
    
    df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    df.set_index('datetime', inplace=True)
    df.drop(['Date', 'Time'], axis=1, inplace=True)
    
    print(f"   Datos cargados: {len(df)} filas")
    
    # Indicadores técnicos
    df['RSI'] = ta.rsi(df['Close'], length=14)
    
    stoch = ta.stoch(df['High'], df['Low'], df['Close'], k=14, d=3, smooth_k=3)
    if stoch is not None:
        stoch.columns = ['STOCHk', 'STOCHd']
        df = pd.concat([df, stoch], axis=1)
    
    macd_result = ta.macd(df['Close'], fast=12, slow=26, signal=9)
    if macd_result is not None:
        df['MACD'] = macd_result['MACD_12_26_9']
    
    df['ATR'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
    
    df['EMA21'] = ta.ema(df['Close'], length=21)
    df['EMA50'] = ta.ema(df['Close'], length=50)
    
    df['body'] = abs(df['Close'] - df['Open'])
    df['upper_wick'] = df['High'] - np.maximum(df['Open'], df['Close'])
    df['lower_wick'] = np.minimum(df['Open'], df['Close']) - df['Low']
    df['range'] = df['High'] - df['Low']
    
    df['upper_wick_pct'] = np.where(df['range'] > 0, df['upper_wick'] / df['range'], 0.0)
    df['lower_wick_pct'] = np.where(df['range'] > 0, df['lower_wick'] / df['range'], 0.0)
    df['body_pct'] = np.where(df['range'] > 0, df['body'] / df['range'], 0.0)
    
    df['EMA21_slope'] = df['EMA21'].pct_change(3) * 100
    df['micro_trend'] = (df['Close'] > df['EMA21']).astype(int)
    
    initial_len = len(df)
    df.dropna(inplace=True)
    print(f"   Después de dropna: {len(df)} filas ({initial_len - len(df)} eliminadas)")
    
    return df

# =====================================================
# 2. CARGA Y PROCESAMIENTO MULTI-TF (BASE 5MIN)
# =====================================================

print("\n" + "="*70)
print("📂 CARGANDO DATOS MULTI-TIMEFRAME (base 5min)")
print("="*70)

df30 = process_df('GOLD#30.csv', '30min')
df15 = process_df('GOLD#15.csv', '15min')
df5  = process_df('GOLD#5.csv',  '5min')

# Renombrar columnas
df30.columns = [col + '_30' for col in df30.columns]
df15.columns = [col + '_15' for col in df15.columns]
df5.columns  = [col + '_5'  for col in df5.columns]

# Base en 5min + merge left de higher TFs
df = df5.copy()
df = df.join(df15, how='left')
df = df.join(df30, how='left')

# Propagamos valores de higher TFs
df.ffill(inplace=True)

print(f"✅ DataFrame combinado (base 5min): {len(df)} filas")
print(f"   Rango: {df.index.min()} a {df.index.max()}")

# =====================================================
# 3. GENERACIÓN DE LABELS - 3 CLASES MUTUAMENTE EXCLUSIVAS
# =====================================================

print("\n" + "="*70)
print(f"🎯 GENERANDO LABELS DE 3 CLASES (≥ {PIPS_THRESHOLD} PIPS)")
print("="*70)

threshold_price = PIPS_THRESHOLD * PIP_SIZE

# Future high/low (solo futuro)
future_high = df['High_5'].shift(-1).rolling(window=LOOKAHEAD_BARS, min_periods=1).max()
future_low  = df['Low_5'].shift(-1).rolling(window=LOOKAHEAD_BARS, min_periods=1).min()

current_close = df['Close_5']

up_big   = (future_high - current_close) >= threshold_price
down_big = (current_close - future_low) >= threshold_price

# 0 = NEUTRAL/ESPERAR, 1 = ALCISTA FUERTE, 2 = BAJISTA FUERTE
conditions = [
    up_big & ~down_big,
    down_big & ~up_big
]
choices = [1, 2]

df['label'] = np.select(conditions, choices, default=0)

# Limpiar filas sin futuro
df.dropna(subset=['label'], inplace=True)

print("📊 Distribución de clases:")
print(df['label'].value_counts().sort_index().to_dict())

# =====================================================
# 4. PREPARACIÓN DE FEATURES Y SPLIT
# =====================================================

features = [col for col in df.columns if col != 'label']
X = df[features]
y = df['label'].values

split_index = int(len(X) * 0.8)
X_train = X.iloc[:split_index]
X_test  = X.iloc[split_index:]
y_train = y[:split_index]
y_test  = y[split_index:]

print(f"\n📊 Train: {len(X_train)} samples")
print(f"📊 Test:  {len(X_test)} samples")

# =====================================================
# 5. ESCALADO
# =====================================================

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# =====================================================
# 6. CONSTRUCCIÓN Y COMPILACIÓN DEL MODELO
# =====================================================

model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu',
                          kernel_regularizer=tf.keras.regularizers.l2(0.001),
                          input_shape=(X_train_scaled.shape[1],)),
    tf.keras.layers.Dropout(0.35),
    tf.keras.layers.BatchNormalization(),
    
    tf.keras.layers.Dense(64, activation='relu',
                          kernel_regularizer=tf.keras.regularizers.l2(0.001)),
    tf.keras.layers.Dropout(0.35),
    tf.keras.layers.BatchNormalization(),
    
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dropout(0.2),
    
    tf.keras.layers.Dense(3, activation='softmax')
])

model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']  # <--- Cambio clave aquí
)

# =====================================================
# 7. CALLBACKS
# =====================================================

callbacks = [
    EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1),
    ModelCheckpoint('best_model_3clases.keras', monitor='val_loss', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-7, verbose=1)
]

# =====================================================
# 8. CLASS WEIGHTS Y ENTRENAMIENTO
# =====================================================

classes = np.unique(y_train)
class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
class_weight_dict = dict(zip(classes, class_weights))

print(f"\n🔧 Class weights: {class_weight_dict}")

history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test_scaled, y_test),
    callbacks=callbacks,
    class_weight=class_weight_dict,
    verbose=1
)
# =====================================================
# 9. EVALUACIÓN
# =====================================================

probabilities = model.predict(X_test_scaled, verbose=0)
y_pred = np.argmax(probabilities, axis=1)

print("\n📊 Classification Report (3 clases):")
print(classification_report(y_test, y_pred,
                          target_names=['NEUTRAL/ESPERAR', 'ALCISTA FUERTE', 'BAJISTA FUERTE']))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# =====================================================
# 10. GUARDADO
# =====================================================

model.save('neural_network_3clases_mtf.keras')
joblib.dump(scaler, 'data_scaler_3clases_mtf.joblib')

with open('feature_names_3clases.txt', 'w') as f:
    for feat in features:
        f.write(f"{feat}\n")

print("\n✅ Archivos guardados:")
print("   - neural_network_3clases_mtf.keras")
print("   - data_scaler_3clases_mtf.joblib")
print("   - feature_names_3clases.txt")

print("\n🎉 ¡Entrenamiento completado!")     