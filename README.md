# anomaly-detection-lab-sklearn

## Português

`anomaly-detection-lab-sklearn` é um laboratório de detecção de anomalias com `scikit-learn`, construído para mostrar um pipeline clássico de unsupervised ML aplicado a transações com comportamento suspeito.

### Storytelling técnico: o que é detecção de anomalias

Em muitas operações, o custo do erro não está na média dos eventos, mas justamente no que foge dela. Uma transação fora do padrão, um comportamento muito mais rápido do que o habitual ou uma combinação improvável de sinais pode ser o ponto em que fraude, abuso ou falha operacional começam a aparecer.

Detecção de anomalias é a tarefa de identificar esses casos raros, desviantes ou potencialmente problemáticos sem depender necessariamente de um classificador supervisionado tradicional. Em ambientes de fraude, risco e observabilidade, esse tipo de pipeline é útil quando:

- há poucos exemplos rotulados;
- o padrão normal muda com o tempo;
- os eventos suspeitos são raros;
- o objetivo é priorizar investigação.

Este projeto mostra um pipeline mínimo com foco em laboratório técnico. A ideia é demonstrar como estruturar um benchmark não supervisionado desde a base bruta até o bundle final de inferência, preservando uma camada de avaliação offline para comparar detectores:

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

### Technical storytelling: what anomaly detection is really about

In many operations, the true cost does not come from the average event, but from the event that breaks the pattern. A transaction at the wrong time, a much higher-than-usual velocity, or an improbable combination of signals is often where fraud, abuse, or operational failure starts to emerge.

Anomaly detection is the task of identifying these rare or deviating cases without relying exclusively on a traditional supervised classifier. This becomes especially useful in fraud, risk, and observability settings where labels are sparse, expensive, or delayed.

This project is designed as a technical lab: it starts with raw transaction generation, benchmarks multiple unsupervised detectors, and keeps a hidden offline reference label only for evaluation and comparison purposes.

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
