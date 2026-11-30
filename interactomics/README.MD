# QNeuroChains / interactomics

Модули интерактома — изучение молекулярных взаимодействий (интерактома) на
разных уровнях биологической организации.

## Структура

```text
interactomics/
├── molecular/                    # Биомолекулярный уровень
│   ├── genomic/
│   │   ├── reference/            # Референсные гены (чужой HTR2A и т.д.)
│   │   └── personal/             # Личные данные (.gitignore)
│   │       └── snps/
│   │           ├── gen_info.tsv
│   │           └── gen_info.vcf
│   ├── binding/                  # Белок-лиганд, белок-белок
│   ├── delivery/                 # Доставка молекул
│   ├── dissociation/             # Диссоциация комплексов
│   ├── packaging/                # Упаковка (вирусные векторы и т.д.)
│   ├── admets/                   # ADME + Toxicity + Synthesizability
│   │   ├── adme/
│   │   ├── toxicity/
│   │   └── synthesizability/
│   └── substrates/
│       └── bbb/                  # Кров-мозговой барьер
├── cellular/                     # Клеточный уровень
│   └── single_cell/
├── neurodynamics/                # Смежный: электрофизиология нейронов
│   └── hodgkin_huxley/
│       ├── activation_functions.py
│       └── formal.py
├── cognitome/                    # Теория функциональных систем (П. К. Анодин)
│   ├── cogs.py
│   ├── linkers.py
│   └── locs.py
├── tissue/                       # Тканевой/органный уровень
│   └── cardiovascular/
├── pathways/                     # Сигнальные пути (ERK, 5-HT2B, BDNF-TrkB)
│   ├── notes.md
│   ├── cell_cycle/
│   ├── signal_transduction/
│   ├── integrations.py
│   └── preprocessor.py
├── visualization/                # Визуализация интерактома
│   ├── molecular_maps/
│   ├── gui/
│   ├── mri/
│   └── pathway_visualizer.py
└── README.md
```

## Правила именования

- Все папки и модули: `lower_snake_case`
- Никаких прописных букв в именах директорий (исключение: акронимы в содержимом файлов)
- Личные данные в `molecular/genomic/personal/` — добавить в `.gitignore`

## Смежные модули (вне interactomics)

```text
QNeuroChains/interpolator/        # Обработка изображений (VAE, MiDaS, FFT)
```
