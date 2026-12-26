Проверка верификатора R3 на реальных моделях.
1. Распакуйте архив. 2. Запустите run_eval.bat (нужен Python 3.9+). 3. Введите ключи в окне: ввод скрыт, ключи не сохраняются.
Без ключей, только проверка набора:  py -3 run_eval.py --check
Меньше повторов:  py -3 run_eval.py --repeats 1
Результат: eval_summary.txt и eval_details.jsonl в этой же папке.
Вызываются только Groq и Gemini. Telegram, GitHub и production не используются.
