# anomaly-detection-lab-sklearn

## Português

`anomaly-detection-lab-sklearn` é um laboratório de detecção de anomalias com `scikit-learn`, construído para mostrar um pipeline clássico de unsupervised ML aplicado a transações com comportamento suspeito.

### Storytelling técnico: o que é detecção de anomalias

Detecção de anomalias é a tarefa de identificar observações raras, desviantes ou potencialmente problemáticas sem depender necessariamente de um classificador supervisionado tradicional. Em ambientes de fraude, risco e observabilidade, esse tipo de pipeline é útil quando:

- há poucos exemplos rotulados;
- o padrão normal muda com o tempo;
- os eventos suspeitos são raros;
- o objetivo é priorizar investigação.

Este projeto mostra um pipeline mínimo com:

- geração de transações normais e anômalas;
- padronização com `StandardScaler`;
- benchmark entre `IsolationForest`, `LocalOutlierFactor` e `OneClassSVM`;
- avaliação quantitativa sobre um rótulo oculto de referência;
- persistência do bundle final.

### Topologia do projeto

- [src/data_factory.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/anomaly-detection-lab-sklearn/src/data_factory.py)
- [src/pipeline.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/anomaly-detection-lab-sklearn/src/pipeline.py)
- [main.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/anomaly-detection-lab-sklearn/main.py)
- [tests/test_pipeline.py](/Users/flaviagaia/Documents/CV_FLAVIA_CODEX/anomaly-detection-lab-sklearn/tests/test_pipeline.py)

### Pipeline

```mermaid
flowchart LR
    A["Generate transactions"] --> B["Scale numeric signals"]
    B --> C["Run anomaly detectors"]
    C --> D["Compare metrics"]
    D --> E["Persist bundle and report"]
```

### Resultados atuais

- `dataset_rows = 920`
- `anomaly_rate = 0.0761`
- `selected_model = isolation_forest`
- `isolation_forest average_precision = 0.9727`
- `local_outlier_factor average_precision = 0.0750`
- `one_class_svm average_precision = 0.4122`

### Observações de benchmark

- O laboratório usa rótulos ocultos apenas para avaliação, preservando a lógica de detecção não supervisionada durante o ajuste dos detectores.
- `IsolationForest` performou melhor no dataset atual porque a base sintética foi construída com desvios claros de valor, horário, velocidade e distância.
- O bundle persistido salva o `StandardScaler`, o `IsolationForest` vencedor e as colunas esperadas pelo pipeline.

### Execução

```bash
python3 main.py
python3 -m unittest discover -s tests -v
python3 -m py_compile main.py src/data_factory.py src/pipeline.py
```

## English

`anomaly-detection-lab-sklearn` is an anomaly detection lab built with `scikit-learn`, benchmarking classic unsupervised detectors on a synthetic transaction dataset with hidden ground truth.

### Current results

- `dataset_rows = 920`
- `anomaly_rate = 0.0761`
- `selected_model = isolation_forest`
- `isolation_forest average_precision = 0.9727`
- `local_outlier_factor average_precision = 0.0750`
- `one_class_svm average_precision = 0.4122`

### Benchmark note

- Hidden labels are used only for evaluation, while the detectors themselves remain unsupervised during fitting.
- `IsolationForest` performs best on the current synthetic dataset because the anomaly generation process creates clear deviations in amount, time, velocity, and distance.
