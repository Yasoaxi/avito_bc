#Решение задачи ранжирования

Модель: CatBoostRanker (QuerySoftMax). Используются групповые статистики, относительные ранги и признаки текстового совпадения.

Запуск

Установить зависимости:

pip install pandas numpy catboost

Разместить файлы train.csv.gz, test.csv.gz и sample_submission.csv в директории с main.py.

python main.py

Результат выполнения — submission.csv.
