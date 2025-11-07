# bank_marketing_sow.py
from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
import time

# Initialize Spark Session
spark = SparkSession.builder \
    .appName("BankMarketing_LogisticRegression") \
    .getOrCreate()

# Load dataset
data = spark.read.csv("bank-full.csv", header=True, inferSchema=True, sep=';')

# Preprocessing
categorical_cols = [field for (field, dtype) in data.dtypes if dtype == "string" and field != "y"]
indexers = [StringIndexer(inputCol=col, outputCol=col + "_index", handleInvalid="keep") for col in categorical_cols]
encoders = [OneHotEncoder(inputCol=col + "_index", outputCol=col + "_vec") for col in categorical_cols]

# Label indexing
label_indexer = StringIndexer(inputCol="y", outputCol="label")

# Assemble features
assembler_inputs = [col + "_vec" for col in categorical_cols] + \
                   [field for (field, dtype) in data.dtypes if dtype in ["double", "int"] and field != "y"]
assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")

# Logistic Regression Model
lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=50, regParam=0.01)

# Create Pipeline
pipeline = Pipeline(stages=indexers + encoders + [label_indexer, assembler, lr])

# Split Data
train_data, test_data = data.randomSplit([0.8, 0.2], seed=42)

# Train Model
start_time = time.time()
model = pipeline.fit(train_data)
training_time = time.time() - start_time

# Evaluate Model
start_eval = time.time()
predictions = model.transform(test_data)
evaluation_time = time.time() - start_eval

# Evaluators
evaluator_acc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
evaluator_auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
evaluator_precision = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="precisionByLabel")
evaluator_recall = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="recallByLabel")
evaluator_f1 = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

# Compute Metrics
accuracy = evaluator_acc.evaluate(predictions)
auc = evaluator_auc.evaluate(predictions)
precision = evaluator_precision.evaluate(predictions)
recall = evaluator_recall.evaluate(predictions)
f1 = evaluator_f1.evaluate(predictions)

# Print Results
print("==================== MODEL PERFORMANCE ====================")
print(f"Training time: {training_time:.2f} sec")
print(f"Evaluation time: {evaluation_time:.2f} sec")
print(f"Accuracy:       {accuracy:.4f}")
print(f"Precision:      {precision:.4f}")
print(f"Recall:         {recall:.4f}")
print(f"F1 Score:       {f1:.4f}")
print(f"AUC:            {auc:.4f}")
print("===========================================================")

spark.stop()
