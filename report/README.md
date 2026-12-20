# Project report: 1413211011 MLOps and AI Systems Engineering

Copy this file (and this whole `reports/` folder) into your own project repository at
`<your-repo>/reports/README.md`, and fill it out as your project progresses. Replace each
`--- answer here ---` placeholder with your actual answer; don't rename headings or remove
questions, since this file may be scraped/validated automatically.

For any question asking for a screenshot, save the image under `reports/figures/` and reference it as:

```markdown
![description](figures/<image>.png)
```

## Overall project checklist

This checklist is *exhaustive*: nobody is expected to check every box. See the module-tagged
checklist on the [Projects page](../pages/projects.md) for the full list; this is a condensed version
for quick reference while filling out the report.

* [ ] Repository set up with Git, branching strategy, CI, pre-commit, Docker, Hydra (M2-M3, M5, Sprint A)
* [ ] Debugging, profiling, and logging used during development (M4)
* [ ] Model trained on Google Cloud, deployed end-to-end (M6, M7)
* [ ] Monitoring instrumented on the deployed application (M8)
* [ ] Experiments tracked / hyperparameters searched (M4, M10)
* [ ] Report filled out and submitted (Sprint B)

## Group information

### Question 1: Group members

> List the group number and the student/member ID for each team member.

240504007 Berra Birinci
240504505 Phoo Thet Chal
240504002 Pınar Ayşe Aslan

### Question 2: Third-party frameworks

> Did you use any open-source frameworks or packages not covered in the course? Which ones, and how
> did they help?
>
> _Recommended length: 0-200 words._

The project uses several open-source libraries and frameworks to support its machine learning and MLOps workflow.

Pandas: Used for data manipulation, processing and analysis.

Scikit-learn: Used for feature extraction, classification and model evaluation.

Uvicorn: Used as the ASGI server for running the FastAPI application.

Evidently: Used for data validation and drift monitoring.

Requests: Used to communicate with the GitHub API and collect issue data.

Joblib: Used for saving and loading trained machine learning models.

These tools helped us build a modular machine learning pipeline while incorporating important MLOps practices such as experiment tracking, reproducibility, API development and monitoring.

## Version control and repository setup

### Question 3: Dependency management

> How did you manage dependencies? What would a new team member need to do to get an exact copy of
> your environment?
>
> _Recommended length: 100-200 words._

Project dependencies were managed using Poetry. The project includes a pyproject.toml file defining the required Python version and dependencies, along with a poetry.lock file to maintain consistent package versions.

A new developer can clone the GitHub repository, install Poetry, and run poetry install to install the required dependencies.

This approach helps ensure a consistent development environment and reduces potential dependency conflicts. Python versions 3.11 and above are supported.

### Question 4: Project structure

> What template (if any) did you scaffold your project from? What did you keep, remove, or add?
>
> _Recommended length: 100-200 words._

The project was developed from scratch without using a predefined template. The directory structure was independently designed to support a modular machine learning workflow.

The `src/` directory contains the main implementation, while `data/`, `models/`, `tests/` and `reports/` organize datasets, model artifacts, tests and documentation. AI tools were also used as supporting resources during development for guidance, troubleshooting and improving the implementation.

### Question 5: Branching and collaboration

> Did your workflow use branches and pull requests? How did you divide work across the group?
>
> _Recommended length: 100-200 words._

The project was developed individually using the `main` branch. No additional branches or pull requests were created. All changes were committed and pushed directly to the GitHub repository through the terminal.

### Question 6: Continuous integration

> Describe your CI setup: what runs (tests, linting, formatting), on what triggers, and on how many
> OS/language versions? Link one of your workflow runs.
>
> _Recommended length: 200-300 words._

GitHub Actions was integrated into the project to automate the issue classification process. Whenever a new issue is created in a repository where the workflow is enabled, the workflow is triggered and analyzes the issue using the trained machine learning model.

The predicted category is then automatically posted as a comment under the issue by a GitHub bot. The workflow is designed to be reusable in other repositories, not just the project's own repository. To make this possible, the README file provides the necessary code and instructions for users to copy the workflow configuration into their own repositories.

This integration demonstrates how the trained model can be connected to GitHub and used in an automated, event-driven workflow.

## Docker and reproducibility

### Question 7: Docker usage

> How did you use Docker in your project? Include how to run your image(s) and a link to one of your
> Dockerfiles.
>
> _Recommended length: 100-200 words._

Docker was used to containerize the project and provide a consistent execution environment. A `Dockerfile` was created to define the application environment and its dependencies, while `.dockerignore` was used to exclude unnecessary files from the build context.

The Docker image was built using `docker build` and containers were started using `docker run`. This allowed the application to be executed in an isolated environment and improved portability and reproducibility across different systems.

### Question 8: Reproducibility

> How did you ensure your experiments were reproducible (config management, seeds, logged
> hyperparameters)?
>
> _Recommended length: 100-200 words._

MLflow was used to track model experiments and evaluation metrics, including F1-score. Different model configurations and model artifacts were also stored in the `models/` directory.

This approach helped maintain a record of the experiments, compare model performance and keep track of the models developed during the project. Dependency management was handled through Poetry to support a consistent development environment.

## The Cloud (Module 6)

### Question 9: Cloud setup

> Did you set up a Google Cloud project for your work? If yes, describe what you used it for. If not,
> explain what you would have used it for.
>
> _Recommended length: 100-200 words._

No Google Cloud project was created for this work. The project was developed and executed entirely on a local machine.

If Google Cloud had been used, it could have provided cloud-based computing resources for model training, cloud storage for datasets and model artifacts, and a hosted environment for deploying the classification API. This would have made the system more accessible and scalable without relying on a local machine.

### Question 10: Cloud services used

> Which Google Cloud services did you use (e.g. Compute Engine, Cloud Storage, Cloud Build, Artifact
> Registry)? What was each one responsible for?
>
> _Recommended length: 100-200 words._

No cloud services were used in the project. All development, data processing, model training and experiment tracking activities were performed locally.

If cloud services had been integrated, Google Cloud Storage could have been used to store datasets and model artifacts, while Compute Engine could have provided remote computing resources for model training. Cloud Run could also have been used to deploy the classification API and make it accessible online.

### Question 11: Training in the cloud

> Did you manage to train your model in the cloud? If yes, how; if not, why not?
>
> _Recommended length: 100-200 words._

All machine learning model training was performed locally on my computer. No cloud-based computing resources or remote training services were used.

The models were trained and evaluated in the local development environment, while MLflow was used to track experiments and compare performance metrics such as F1-score.

### Question 12: Cloud screenshots

> Include 1-2 screenshots showing your cloud resources (storage bucket, artifact registry, build
> history, or equivalent).

No cloud platform was used during the project; therefore, cloud infrastructure screenshots are not available. All development and machine learning experiments were conducted locally.

## Debugging, profiling, and logging (Module 4)

### Question 13: Debugging, profiling, and logging

> Describe a bug you tracked down with a debugger, a bottleneck you found with a profiler, or what
> you logged during training and why it mattered.
>
> _Recommended length: 100-200 words._

Debugging was mainly performed by monitoring terminal outputs and checking HTTP response status codes during data collection.

Several issues were encountered while interacting with the GitHub API, including HTTP 422 errors related to pagination and authentication problems caused by exhausted API tokens. These issues were investigated by examining API responses, updating tokens and adjusting the data collection process

## Deployment and testing (Module 7)

### Question 14: API

> Did you write an API for your model? How, and with what framework?
>
> _Recommended length: 100-200 words._

FastAPI was used to develop a REST API that connects the trained machine learning model with external applications. The API provides two main endpoints:

- `GET /health`: Checks whether the API is running properly.
- `POST /predict`: Accepts an issue title and description, then returns a predicted category from four possible triage categories.

Uvicorn is used to run the API locally. FastAPI automatically generates interactive API documentation through Swagger UI, accessible at `/docs`. This interface allows users to inspect the available endpoints, review request and response schemas, and test predictions directly from the browser.

![FastAPI Swagger UI](figures/q14_api.png)

### Question 15: Deployment

> Did you deploy your API (locally or in the cloud)? How do you invoke it?
>
> _Recommended length: 100-200 words._

The application was deployed and tested locally on my development machine. The FastAPI application was served using Uvicorn and accessed through `http://127.0.0.1:8000`. The API was also tested through the automatically generated Swagger UI, where the available endpoints and prediction functionality could be examined.

Docker was used to prepare the application for containerization. A Docker image named `github-issue-triage:latest` was successfully built, providing a packaged environment for the application and its dependencies.

However, the application was not deployed to a public cloud platform or an external server. All development, model training and API testing activities were performed locally. As a result, the API was accessible through the local development environment rather than a publicly available URL.

### Question 16: Testing

> Did you write functional and/or load tests for your API? What were the results?
>
> _Recommended length: 100-200 words._

The model was evaluated using separate training, validation and test stages. TF-IDF Vectorization was used to convert issue text into numerical features, while Logistic Regression was selected as the classification algorithm. Both word-level and character-level (`char_wb`) features were included.

Model performance was assessed using Scikit-learn's `classification_report`, which provides precision, recall and F1-score metrics. Confusion matrices were also generated to examine correct and incorrect predictions across the issue categories.

The model achieved an F1-score of **0.81 on the training set, 0.76 on the validation set and 0.75 on the test set**. These results indicate relatively consistent performance on unseen data, with a small decrease compared to the training score.

The API was manually tested through FastAPI's Swagger UI to verify the prediction endpoint and its responses. However, no automated unit tests or dedicated load tests were implemented.

## Monitoring (Module 8)

### Question 17: Monitoring

> Did you implement monitoring for your deployed model? What does it track, and how would it help the
> longevity of the application if not implemented?
>
> _Recommended length: 100-200 words._

Evidently AI was integrated into the project to monitor data drift and identify changes in the distribution of GitHub issues compared to the training dataset.

A monitoring script was developed in `src/monitoring/data_drift.py`. It compares the training dataset with the validation dataset by analyzing ten features, including issue categories, repository information, title and body lengths, and word counts. Evidently generates an interactive HTML report that highlights changes in these distributions.

The monitoring script was successfully executed, and the generated report detected data drift in 7 out of 10 columns (70%). This indicates noticeable differences between the training and validation data distributions.

Although continuous real-time monitoring was not implemented, this functionality provides a foundation for identifying data distribution changes. Such monitoring can help maintain model reliability by indicating when further evaluation, updated training data, or model retraining may be necessary.

The report is saved as `reports/data_drift_validation.html`.

![Evidently Data Drift Report](figures/q17_data_drift.png)

## Experiment tracking (Module 4 / Module 10)

### Question 18: Experiment tracking

> Did you use an experiment tracker (e.g. W&B) or a hyperparameter search tool (e.g. Optuna)? Include
> 1-3 screenshots of your tracked experiments.
>
> _Recommended length: 100-200 words + screenshots._

MLflow was used as the experiment tracking tool throughout the project. It provided a centralized interface for recording and comparing machine learning experiments.

Different training, validation and testing runs were logged with their evaluation metrics, execution durations and model artifacts. Metrics such as accuracy, precision, recall and F1-score were tracked to evaluate model performance and compare different experiment runs.

The trained model artifacts were also logged and stored through MLflow, making it easier to keep track of model versions and experiment results.

No dedicated hyperparameter optimization tool, such as Optuna, was used. Instead, MLflow was primarily used for experiment tracking, performance comparison and model artifact management.

Three screenshots of the MLflow interface are included to demonstrate the tracked experiments, evaluation metrics and training runs.

![MLflow Experiment Overview](figures/q18_mlflow_overview.png)

![MLflow Model Metrics](figures/q18_mlflow_metrics.png)

![MLflow Training Runs](figures/q18_mlflow_runs.png)

## Overall discussion

### Question 19: Architecture diagram

> Include a diagram of your overall system architecture and explain the steps in it.
>
> _Recommended length: 200-400 words + diagram._

The system consists of two main workflows: model development and automated issue classification.

**1. Data Collection and Model Development**

First, GitHub issues are collected from FastAPI, pandas and scikit-learn repositories through the GitHub API. The collected data is processed, categorized and divided into training, validation and test datasets.

Next, TF-IDF vectorization extracts both word-level and character-level features from issue titles and descriptions. These features are used to train a Logistic Regression classifier, which predicts one of four categories: bug, documentation, feature request or question.

MLflow tracks experiment runs, evaluation metrics and model artifacts. Additionally, Evidently is used to compare training and validation data distributions and generate data drift reports.

**2. Issue Classification and Integration**

When a new issue is opened in a repository where the GitHub Actions workflow is enabled, the workflow is triggered. The issue information is sent to the prediction service, where the trained model processes the text and predicts its category.

The predicted category is then automatically posted as a comment under the GitHub issue by a bot.

FastAPI provides the prediction endpoint, while Uvicorn runs the API locally. Docker is used to package the application and its dependencies into a container image.

The system was developed and tested locally. Public cloud deployment and continuous real-time monitoring were not implemented.

![Diagram](figures/github_issue_triage_architecture.png)

### Question 20: Struggles

> What were the biggest struggles in the project, and how did you address them?
>
> _Recommended length: 200-400 words._

One of the biggest challenges during the project was collecting a sufficiently balanced dataset from GitHub. The goal was to gather issues belonging to four categories: bug, documentation, feature request and question. However, the number of available issues varied significantly across these categories. While bug and feature request issues were relatively easy to find, documentation and question issues were considerably less common. This made it difficult to create a balanced dataset using the initially selected repositories.

To address this problem, an additional data collection process was carried out specifically for the documentation and question categories. During this process, multiple GitHub repositories were explored to increase the number of available examples. This helped expand the dataset and improve the representation of the underrepresented categories.

Another major challenge was the quality and consistency of issue labels. Initially, the labels collected from GitHub were assumed to be correct and were used to train the classification model. However, during model evaluation, we noticed that some issues had been assigned inappropriate or misleading labels. Since the model learns directly from the provided labels, these inconsistencies negatively affected its prediction performance.

To solve this problem, the labeling process was revisited. Incorrect or unsuitable labels were identified and corrected to better match the actual content and intent of each issue. The dataset was then improved to provide more reliable training examples.

These challenges demonstrated that machine learning performance depends not only on the choice of algorithm but also heavily on dataset quality, class distribution and label consistency. Addressing these problems helped improve the reliability of the training data and the overall classification process.

### Question 21: Contributions and AI tool usage

> State each team member's individual contributions. Additionally, state if/how you used generative
> AI tools (ChatGPT, Copilot, etc.) in the project.
>
> _Recommended length: 50-300 words._

The project was developed collaboratively by three team members, with responsibilities distributed across different stages of development.

- **Berra Birinci:** Coordinated the overall development process, worked on GitHub issue collection and data preprocessing, identified inconsistencies in the original issue labels, developed and evaluated the machine learning model, and implemented the FastAPI prediction service. She also integrated MLflow for experiment tracking and Evidently for data drift analysis.

- **Pınar Ayşe Aslan:** Contributed to collecting issues from GitHub repositories, organizing the dataset, reviewing issue categories, and correcting incorrectly assigned labels. She also supported the documentation of the project's development process.

- **Phoo Thet Chal:** Contributed to GitHub issue collection and dataset preparation, particularly by reviewing and correcting issue labels. She also supported the development of the GitHub Actions automation workflow, testing activities, and project documentation.

Generative AI tools, particularly ChatGPT, were used as supporting resources throughout the project. ChatGPT helped explain technical concepts, suggest implementation approaches, troubleshoot coding errors, improve documentation, and interpret model evaluation results. An AI agent was also used to assist with development-related tasks. These tools served as development assistants rather than replacements for the team's work. The team reviewed the generated suggestions and made the final implementation decisions.

### Question 22: Extras

> Did you implement anything not covered by the questions above (a frontend, extra monitoring, a
> Kubernetes cluster, etc.)? What, and why?
>
> _Recommended length: 0-200 words._

In addition to the main components described in the previous questions, several extra features were implemented to improve the usability, maintainability and reusability of the system.

First, an interactive API documentation interface was provided through FastAPI's automatically generated Swagger UI. This allows users to explore the available endpoints, examine request and response formats, and test predictions directly from a browser without requiring a separate frontend application.

A health check endpoint (`/health`) was also implemented to verify whether the API is running correctly.

Furthermore, an HTML-based data drift report was generated using Evidently, allowing changes in the distribution of issue data to be inspected visually.

Finally, the GitHub Actions workflow was designed to be reusable in other repositories. Instructions and configuration examples were included in the README file so that other developers can integrate the automated issue classification workflow into their own projects.

These additional features were implemented to make the system easier to test, monitor, maintain and adapt to different GitHub repositories.
