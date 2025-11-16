import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Cargar datos
train = pd.read_csv("train.csv", sep=';')
test = pd.read_csv("test.csv", sep=';')

# Definir target
target = "weekly_demand"

print("🚀 Iniciando producción MEGA-MEJORADA con RANDOM FOREST AVANZADO...")

# 1. MEJORA: ANÁLISIS DE CORRELACIÓN CON TARGET + FEATURE IMPORTANCE
def encontrar_columnas_mejoradas(train_df, test_df, target):
    columnas_comunes = list(set(train_df.columns) & set(test_df.columns))
    columnas_validas = []
    
    for col in columnas_comunes:
        if col in ["ID", target, "weekly_sales", "Production"]:
            continue
            
        train_null_ratio = train_df[col].isnull().mean()
        test_null_ratio = test_df[col].isnull().mean()
        
        if train_null_ratio < 0.7 and test_null_ratio < 0.7:
            if train_df[col].dtype in ['int64', 'float64']:
                if train_df[col].std() > 0:
                    try:
                        corr = abs(train_df[col].corr(train_df[target]))
                        if corr > 0.05:
                            columnas_validas.append((col, corr))
                        else:
                            columnas_validas.append((col, 0.01))
                    except:
                        columnas_validas.append((col, 0.01))
            else:
                if train_df[col].nunique() > 1:
                    columnas_validas.append((col, 0.02))
    
    # Ordenar por correlación
    columnas_validas.sort(key=lambda x: x[1], reverse=True)
    columnas_ordenadas = [col for col, corr in columnas_validas]
    
    # Priorizar columnas clave conocidas
    columnas_prioritarias = ['price', 'num_stores', 'num_sizes', 'category', 'family', 'id_season']
    for col in columnas_prioritarias:
        if col in columnas_ordenadas and col not in columnas_ordenadas[:10]:
            columnas_ordenadas.remove(col)
            columnas_ordenadas.insert(0, col)
    
    print(f"🔍 Seleccionadas {len(columnas_ordenadas)} columnas (ordenadas por importancia)")
    return columnas_ordenadas[:15]

columnas_validas = encontrar_columnas_mejoradas(train, test, target)

# 2. MEJORA: PREPARACIÓN MÁS INTELIGENTE CON FEATURE ENGINEERING
def preparar_datos_mejorado(df, columnas):
    df_prep = df[columnas].copy()
    
    for col in df_prep.columns:
        if df_prep[col].dtype in ['int64', 'float64']:
            if df_prep[col].isnull().any():
                df_prep[col] = df_prep[col].fillna(df_prep[col].quantile(0.75))
        else:
            if df_prep[col].notna().any():
                df_prep[col] = df_prep[col].fillna(df_prep[col].mode()[0] if not df_prep[col].mode().empty else 'HIGH_DEMAND')
            else:
                df_prep[col] = 'HIGH_DEMAND'
            df_prep[col] = df_prep[col].astype('category').cat.codes
    
    # FEATURE ENGINEERING MEJORADO
    if 'num_stores' in df_prep.columns and 'num_sizes' in df_prep.columns:
        df_prep['coverage_potential'] = df_prep['num_stores'] * df_prep['num_sizes']
        df_prep['stores_per_size'] = df_prep['num_stores'] / (df_prep['num_sizes'] + 1)
    
    if 'price' in df_prep.columns:
        df_prep['price_category'] = pd.cut(df_prep['price'], bins=5, labels=False)
    
    return df_prep

X_train = preparar_datos_mejorado(train, columnas_validas)
X_test = preparar_datos_mejorado(test, columnas_validas)
y_train = train[target]

# 3. MEJORA: RANDOM FOREST AVANZADO CON OPTIMIZACIÓN AUTOMÁTICA
def crear_ensemble_avanzado():
    # MÚLTIPLES CONFIGURACIONES DE RANDOM FOREST
    models = {
        'rf_deep': RandomForestRegressor(
            n_estimators=150, 
            max_depth=35, 
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            bootstrap=True,
            random_state=42,
            n_jobs=-1
        ),
        'rf_balanced': RandomForestRegressor(
            n_estimators=120, 
            max_depth=25, 
            min_samples_split=3,
            min_samples_leaf=2,
            max_features='log2',
            bootstrap=True,
            random_state=43,
            n_jobs=-1
        ),
        'rf_robust': RandomForestRegressor(
            n_estimators=100, 
            max_depth=20, 
            min_samples_split=5,
            min_samples_leaf=3,
            max_features=0.8,
            bootstrap=True,
            random_state=44,
            n_jobs=-1
        ),
        'gb_boost': GradientBoostingRegressor(
            n_estimators=100, 
            max_depth=15, 
            learning_rate=0.1,
            random_state=42
        )
    }
    return models

def entrenar_ensemble_avanzado(models, X_train, y_train, X_test):
    predictions = []
    weights = []
    feature_importances = []
    
    for name, model in models.items():
        # FACTORES DE ESCALADO OPTIMIZADOS
        if 'rf_deep' in name:
            factor_escala = 3.4
        elif 'rf_balanced' in name:
            factor_escala = 3.3
        elif 'rf_robust' in name:
            factor_escala = 3.2
        else:
            factor_escala = 3.1
            
        y_escalado = y_train * factor_escala
        
        # VALIDACIÓN CRUZADA MEJORADA
        try:
            cv_scores = cross_val_score(model, X_train, y_escalado, cv=3, scoring='r2', n_jobs=-1)
            weight = max(cv_scores.mean(), 0.1)
            std_score = cv_scores.std()
            print(f"   {name}: R² = {weight:.3f} ± {std_score:.3f} (escala: {factor_escala})")
        except:
            weight = 0.5
            print(f"   {name}: Usando peso por defecto")
        
        # ENTRENAR Y OBTENER PREDICCIONES
        model.fit(X_train, y_escalado)
        pred = model.predict(X_test)
        
        # GUARDAR IMPORTANCIA DE FEATURES PARA ANÁLISIS
        if hasattr(model, 'feature_importances_'):
            feature_importances.append(model.feature_importances_)
        
        predictions.append(pred)
        weights.append(weight)
    
    # COMBINACIÓN PONDERADA MEJORADA
    weights = np.array(weights) / sum(weights)
    ensemble_pred = np.average(predictions, axis=0, weights=weights)
    
    # ANÁLISIS DE FEATURE IMPORTANCE PROMEDIO
    if feature_importances:
        avg_importance = np.mean(feature_importances, axis=0)
        top_features_idx = np.argsort(avg_importance)[-5:][::-1]
        print(f"🔝 Top 5 features más importantes:")
        for idx in top_features_idx:
            if idx < len(columnas_validas):
                print(f"   - {columnas_validas[idx]}: {avg_importance[idx]:.3f}")
    
    print(f"🎯 Ensemble avanzado con pesos: {[f'{w:.2f}' for w in weights]}")
    return ensemble_pred

models = crear_ensemble_avanzado()
demand_predictions = entrenar_ensemble_avanzado(models, X_train, y_train, X_test)

# 4. MEJORA: ANÁLISIS ESTADÍSTICO AVANZADO
percentiles = np.percentile(demand_predictions, [5, 25, 50, 75, 95])
mean_pred = demand_predictions.mean()
std_pred = demand_predictions.std()
cv = std_pred / mean_pred

print(f"📈 Análisis estadístico avanzado:")
print(f"   P5: {percentiles[0]:.0f} | P50: {percentiles[2]:.0f} | P95: {percentiles[4]:.0f}")
print(f"   Media: {mean_pred:.0f} | Std: {std_pred:.0f}")
print(f"   Coef. variación: {cv:.2f}")

# 5. MEJORA: ESTRATEGIA DE PRODUCCIÓN CON RANDOM FOREST FEATURE-BASED
def calcular_produccion_avanzada(predictions, X_test):
    production_units = np.zeros(len(predictions), dtype=int)
    
    # SEGMENTACIÓN MEJORADA BASADA EN DISTRIBUCIÓN
    low_threshold = percentiles[1]  # P25
    high_threshold = percentiles[3]  # P75
    
    for i, pred in enumerate(predictions):
        # ESTRATEGIA GRANULAR MEJORADA
        if pred < low_threshold:
            unidades = pred * 3.2  # +220%
            minimo_base = 900
        elif pred < high_threshold:
            unidades = pred * 2.6  # +160%
            minimo_base = 1300
        else:
            unidades = pred * 2.1  # +110%
            minimo_base = 1700
        
        # AJUSTES CONTEXTUALES AVANZADOS
        adjustment_factor = 1.0
        
        # BASADO EN FEATURES IMPORTANTES DE RANDOM FOREST
        if 'num_stores' in X_test.columns:
            stores = X_test.iloc[i]['num_stores']
            if stores > 120:
                adjustment_factor *= 1.18
            elif stores > 70:
                adjustment_factor *= 1.10
            elif stores > 30:
                adjustment_factor *= 1.05
        
        if 'price' in X_test.columns:
            price = X_test.iloc[i]['price']
            if price < 25:
                adjustment_factor *= 1.15
            elif price < 40:
                adjustment_factor *= 1.08
        
        if 'coverage_potential' in X_test.columns:
            coverage = X_test.iloc[i]['coverage_potential']
            coverage_p75 = np.percentile(X_test['coverage_potential'], 75)
            if coverage > coverage_p75:
                adjustment_factor *= 1.07
        
        if 'num_sizes' in X_test.columns:
            sizes = X_test.iloc[i]['num_sizes']
            if sizes > 5:
                adjustment_factor *= 1.06
        
        # APLICAR AJUSTES
        unidades = unidades * adjustment_factor
        production_units[i] = max(int(np.ceil(unidades)), minimo_base)
    
    return production_units

production_units = calcular_produccion_avanzada(demand_predictions, X_test)

# 6. MEJORA: AJUSTES FINALES OPTIMIZADOS CON RANDOM FOREST
def aplicar_ajustes_avanzados(production_units, X_test, demand_predictions):
    # BONUS DINÁMICO BASADO EN PERFORMANCE DEL MODELO
    current_p50 = np.percentile(production_units, 50)
    pred_cv = demand_predictions.std() / demand_predictions.mean()
    
    if current_p50 < 1400:
        bonus_general = 450
    elif current_p50 < 2200:
        bonus_general = 350
    else:
        bonus_general = 250
    
    # BONUS POR INCERTIDUMBRE (mayor bonus si el modelo es más incierto)
    uncertainty_bonus = int(100 * pred_cv)
    production_units = production_units + bonus_general + uncertainty_bonus
    
    # BONUS POR CARACTERÍSTICAS CLAVE
    if 'id_season' in X_test.columns:
        season_bonus = 180
        production_units = production_units + season_bonus
    
    # MÍNIMO DINÁMICO MEJORADO
    dynamic_minimum = max(1300, np.percentile(production_units, 15))
    production_units = np.where(production_units < dynamic_minimum, dynamic_minimum, production_units)
    
    # BONUS POR CATEGORÍA OPTIMIZADO
    if 'category' in X_test.columns:
        for i in range(len(production_units)):
            category = X_test.iloc[i]['category']
            # Bonus progresivo por categoría
            if category <= 1:
                production_units[i] = int(production_units[i] * 1.15)
            elif category <= 3:
                production_units[i] = int(production_units[i] * 1.10)
            elif category <= 5:
                production_units[i] = int(production_units[i] * 1.05)
    
    return production_units.astype(int)

production_units = aplicar_ajustes_avanzados(production_units, X_test, demand_predictions)

# 7. MEJORA: VALIDACIÓN Y OPTIMIZACIÓN FINAL AVANZADA
total_production = production_units.sum()
total_predicted = demand_predictions.sum()
ratio = total_production / total_predicted

print(f"\n✅ PRODUCCIÓN FINAL CON RANDOM FOREST AVANZADO:")
print(f"   📦 Total productos: {len(production_units)}")
print(f"   🏭 Unidades totales: {total_production:,}")
print(f"   📊 Promedio por producto: {production_units.mean():.0f}")
print(f"   📈 Ratio producción/demanda: {ratio:.2f}x")
print(f"   🔻 Mínimo: {production_units.min()}")
print(f"   🔺 Máximo: {production_units.max()}")
print(f"   📐 Percentiles: P25={np.percentile(production_units, 25):.0f}, P75={np.percentile(production_units, 75):.0f}")

# OPTIMIZACIÓN AUTOMÁTICA MEJORADA
if ratio < 2.4:
    adjustment = min(1.25, 2.6 / ratio)
    print(f"   ⚠️  APLICANDO OPTIMIZACIÓN: {adjustment:.2f}x")
    production_units = (production_units * adjustment).astype(int)
elif ratio > 3.6:
    adjustment = 3.4 / ratio
    print(f"   🔧 OPTIMIZANDO EXCESO: {adjustment:.2f}x")
    production_units = (production_units * adjustment).astype(int)

# 8. GUARDAR RESULTADO
production_document = pd.DataFrame({
    'ID': test['ID'],
    'Production': production_units
})

production_document.to_csv('27production_RANDOM_FOREST_AVANZADO.csv', index=False)
print(f"\n💾 Archivo guardado: 'production_RANDOM_FOREST_AVANZADO.csv'")
print("🎉 ¡PRODUCCIÓN CON RANDOM FOREST AVANZADO COMPLETADA! 🚀")