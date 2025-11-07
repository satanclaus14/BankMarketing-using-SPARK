# ================================================================
# Project: Bank Marketing Prediction using PySpark
# Dataset: bank-full.csv (UCI Bank Marketing Dataset)
# Task: Classification (Predict if client subscribed to a term deposit)
# ================================================================

from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.mllib.evaluation import MulticlassMetrics
import time

# ---------------------------------------------------------------
# 1. Initialize Spark
# ---------------------------------------------------------------
spark = SparkSession.builder \
    .appName("BankMarketingClassification") \
    .getOrCreate()

# ---------------------------------------------------------------
# 2. Load Dataset
# ---------------------------------------------------------------
# Update the path if needed (e.g., /home/user/project/data/bank-full.csv)
data_path = "bank-full.csv"

df = spark.read.csv(data_path, header=True, sep=";", inferSchema=True)
print(f"✅ Loaded {df.count()} records and {len(df.columns)} columns")

# Clean column names (replace . with _)
for c in df.columns:
    df = df.withColumnRenamed(c, c.replace(".", "_"))

# ---------------------------------------------------------------
# 3. Define Features and Label
# ---------------------------------------------------------------
label_col = "y"  # Target column (yes/no)
categorical_cols = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "poutcome"
]
numeric_cols = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]

# ---------------------------------------------------------------
# 4. Preprocessing Pipeline
# ---------------------------------------------------------------
# Convert target label to numeric
label_indexer = StringIndexer(inputCol=label_col, outputCol="label")

# Encode categorical variables
indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in categorical_cols]
encoders = [OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_vec") for c in categorical_cols]

# Assemble all features into one vector
assembler_inputs = [f"{c}_vec" for c in categorical_cols] + numeric_cols
assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="raw_features")

# Scale features
scaler = StandardScaler(inputCol="raw_features", outputCol="features")

# ---------------------------------------------------------------
# 5. Define Model (Random Forest Example)
# ---------------------------------------------------------------
model = RandomForestClassifier(
    labelCol="label",
    featuresCol="features",
    numTrees=100,
    maxDepth=8,
    seed=42
)

# Build full pipeline
pipeline = Pipeline(stages=indexers + encoders + [assembler, scaler, label_indexer, model])

# ---------------------------------------------------------------
# 6. Split Dataset
# ---------------------------------------------------------------
train_df, test_df = df.randomSplit([0.7, 0.3], seed=42)
print(f"📊 Training: {train_df.count()} | Testing: {test_df.count()}")

# ---------------------------------------------------------------
# 7. Train Model and Evaluate
# ---------------------------------------------------------------
t0 = time.time()
pipeline_model = pipeline.fit(train_df)
train_time = time.time() - t0

t0 = time.time()
predictions = pipeline_model.transform(test_df)
eval_time = time.time() - t0

# ---------------------------------------------------------------
# 8. Performance Metrics
# ---------------------------------------------------------------
bce = BinaryClassificationEvaluator(rawPredictionCol="probability", labelCol="label", metricName="areaUnderROC")
auc = bce.evaluate(predictions)

pred_and_labels = predictions.select("prediction", "label").rdd.map(lambda r: (float(r[0]), float(r[1])))
metrics = MulticlassMetrics(pred_and_labels)

accuracy = metrics.accuracy
precision = metrics.precision(1.0)
recall = metrics.recall(1.0)
f1 = metrics.fMeasure(1.0)

# ---------------------------------------------------------------
# 9. Print Results
# ---------------------------------------------------------------
print("\n===================== MODEL PERFORMANCE =====================")
print(f"Training time: {train_time:.2f} sec")
print(f"Evaluation time: {eval_time:.2f} sec")
print(f"Accuracy:       {accuracy:.4f}")
print(f"Precision:      {precision:.4f}")
print(f"Recall:         {recall:.4f}")
print(f"F1 Score:       {f1:.4f}")
print(f"AUC:            {auc:.4f}")
print("==============================================================")

spark.stop()
