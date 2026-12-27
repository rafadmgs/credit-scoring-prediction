import mlflow

from ..mlflow_config import EXPERIMENT_NAME


def log_model_run(
    model_name: str,
    params: dict,
    metrics: dict,
    fold_metrics: dict | None = None,
    tags: dict | None = None,
) -> str:
    """Log one model configuration, its parameters, aggregated metrics, individual cross-validation results and optional metadata in MLflow."""

    # Set the project experiment explicitly to ensure that every model run is stored in the correct MLflow experiment.
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Start a single MLflow run for this model configuration so that all aggregated and fold-level results remain grouped together.
    with mlflow.start_run(run_name=model_name) as run:

        # Log the model hyperparameters to record the exact configuration used during training and make comparisons between different model settings possible.
        mlflow.log_params(params)

        # Log the aggregated evaluation metrics, such as the mean and standard deviation across folds, to summarize the overall model performance.
        mlflow.log_metrics(metrics)

        # Log each fold-level metric using its fold number as the step, allowing individual cross-validation results to be inspected within the same run.
        if fold_metrics:
            for metric_name, values in fold_metrics.items():
                for fold_number, value in enumerate(values, start=1):
                    mlflow.log_metric(metric_name, value, step=fold_number)

        # Log optional tags to add descriptive information about the model, dataset or experiment and make runs easier to organize and filter.
        if tags:
            mlflow.set_tags(tags)

        # Return the unique run identifier so the experiment can be retrieved and referenced later.
        return run.info.run_id