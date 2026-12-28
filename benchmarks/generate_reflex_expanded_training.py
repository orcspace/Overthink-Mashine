"""Deterministic synthetic expanded training corpus; never reads test/dev files.

Designed from the nine-tool catalogue and general intent categories. The
bilingual templates intentionally mix commands, conversational mentions, hard
negatives, corrections, fragments and broad requests. Repetitive templates are
NOT equivalent to independently collected human voice utterances. No data from
actual users, model output, heldout fixtures, or the independent new test set.
"""
from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent

# Each tuple contains authored phrasings and distinct synthetic arguments.
# Names and arguments are not learned from test rows.
TOOLS={
'en':{
'open_app':(['Could you launch {} now?','Bring up {} on this machine, thanks.','Actually I need {}, not the previous window.','Please switch to {}.','Start {} as my next application.','Leave the current program alone and show {}.'],
['the calculator','a text editor','the web browser','the local file manager','the music player','my calendar','system settings','the browser','the notepad app','the calendar application','the settings panel','the explorer']),
'set_volume':(['Set the output level to {}.','Adjust system volume so it reads {}.','Correction: make the volume {} exactly.','Please bring speaker volume to {}.','Use {} for the audio level, not the earlier value.','I want the system sound at {} now.'],
['18 percent','42%','seventy percent','9 percent','81%','35 per cent','twenty-five percent','55%','forty percent','97 percent','12%','sixty-three percent']),
'set_timer':(['Start a countdown lasting {}.','Give me a timer for {} starting now.','Correction: I meant a {} countdown.','Set up one timer for {} please.','Begin timing {} from this moment.','Use the timer duration {} instead.'],
['six minutes','75 seconds','one hour','three minutes and ten seconds','eight seconds','twenty-five minutes','two hours','ninety seconds','14 minutes','four minutes','11 seconds','half an hour']),
'play_media':(['Play the track titled {}.','Put on the recording called {}.','Start playback of {} now.','I meant {} — play that instead.','Could you find and play {}?','Cue the audio named {}.'],
['"Morning Glass"','"Amber Trail"','"The Small Lantern"','"Winter Window"','"Harbor Notes"','"Lunar Steps"','"Velvet Orchard"','"Quiet Harbor"','"Blue Paper"','"Mountain Echo"','"First Snowfall"','"Neon Compass"']),
'get_weather':(['Tell me the current weather in {}.','Fetch today’s weather conditions for {}.','What is the weather right now in {}?','Look up the present weather in {}.','I meant the city {}, get its weather.','Show today’s forecast for {}.'],
['Oslo','Nairobi','Lisbon','Seoul','Accra','Riga','Tallinn','Montreal','Lima','Vienna','Cairo','Dublin']),
'create_note':(['Create a local note containing exactly: {}.','Save this as a note: {}.','Write down the following reminder: {}.','Actually make the note say {}.','Please record this text in a note: {}.','Keep a note with these words: {}.'],
['pack the adapter','return the borrowed pen','bring a notebook on Friday','check the garden gate','practice two exercises','water the kitchen plant','save the meeting room number','buy oranges','charge the spare battery','send the draft later','pick up the blue folder','read chapter seven']),
'search_docs':(['Search the local project docs for {}.','Find mentions of {} in our documentation.','Look through the project documents for {}.','Query the indexed docs about {}.','Could you search our local manual for {}?','Check the repository docs for the phrase {}.'],
['request retries','audio buffering','configuration defaults','database fixtures','cancellation signals','image dimensions','session expiry','cache invalidation','tool schemas','font packaging','test coverage','window geometry']),
'show_file':(['Reveal {} in the file manager only.','Show where {} is located, without opening it.','Locate {} in Explorer.','Highlight the local file {} in its folder.','I need to see {} in the directory view.','Find the path {} and show the file location.'],
['src/worker.py','docs/design.md','assets/logo.svg','config/local.json','tests/test_cache.py','README.md','scripts/build.sh','data/example.jsonl','ui/main.ts','models/config.json','notes/plan.txt','lib/parser.py']),
 'toggle_mute':(['Please {}.','Could you {} now?','Set the sound control so that you {}.','Correction: {} instead.','I need you to {} for this session.','On this device, {}.'],
['mute my microphone','unmute my microphone','mute the speakers','unmute the speakers','turn on microphone mute','turn off speaker mute','silence microphone input','restore microphone sound','silence the output speakers','disable speaker muting','switch microphone muting off','enable speaker mute'])},
'ru':{
'open_app':(['Пожалуйста, запусти {}.','Открой сейчас {} на компьютере.','Нет, вместо предыдущего окна мне нужен {}.','Перейди в {}, пожалуйста.','Запусти приложение {} следующим.','Оставь старое окно и покажи {}.'],
['калькулятор','текстовый редактор','браузер','файловый менеджер','музыкальный плеер','календарь','экран настроек','интернет-браузер','блокнот','календарь системы','панель настроек','проводник']),
'set_volume':(['Поставь громкость ровно на {}.','Установи системный звук на {}.','Поправка: громкость должна быть {}.','Громкость динамиков сделай {}.','Вместо прежнего числа выставь звук {}.','Сейчас хочу уровень громкости {}.'],
['19 процентов','43%','семьдесят процентов','8 процентов','83%','36 процентов','двадцать шесть процентов','56%','сорок процентов','96 процентов','13%','шестьдесят два процента']),
'set_timer':(['Запусти отсчёт продолжительностью {}.','Поставь таймер на {} с текущего момента.','Поправка: отсчёт должен длиться {}.','Установи один таймер на {}.','Начни засекать {} прямо сейчас.','Вместо прежней длительности таймера используй {}.'],
['шесть минут','76 секунд','один час','три минуты и десять секунд','восемь секунд','двадцать пять минут','два часа','девяносто секунд','15 минут','четыре минуты','12 секунд','полчаса']),
'play_media':(['Включи запись с названием {}.','Поставь композицию {}.','Начни воспроизведение {} сейчас.','Нет, я имел в виду {}, включи её.','Найди и воспроизведи {}.','Запусти аудио под названием {}.'],
['«Утреннее стекло»','«Янтарная тропа»','«Маленький фонарь»','«Зимнее окно»','«Записки гавани»','«Лунные шаги»','«Бархатный сад»','«Тихая пристань»','«Синяя бумага»','«Горное эхо»','«Первый снег»','«Неоновый компас»']),
'get_weather':(['Скажи текущую погоду: {}.','Узнай погоду на сегодня для города {}.','Какая сейчас погода в городе {}?','Посмотри настоящую погоду для города {}.','Нет, интересует город {}, узнай погоду там.','Покажи сегодняшний прогноз для города {}.'],
['Осло','Найроби','Лиссабон','Сеул','Аккра','Рига','Таллин','Монреаль','Лима','Вена','Каир','Дублин']),
'create_note':(['Создай локальную заметку с точным текстом: {}.','Сохрани в заметку: {}.','Запиши напоминание словами: {}.','Исправь заметку на фразу {}.','В заметку внеси именно этот текст: {}.','Оставь заметку со словами {}.'],
['упаковать переходник','вернуть ручку','принести тетрадь в пятницу','проверить калитку','сделать два упражнения','полить растение на кухне','записать номер переговорной','купить апельсины','зарядить запасной аккумулятор','отправить черновик позже','забрать синюю папку','прочитать седьмую главу']),
'search_docs':(['Поищи в локальной документации {}.','Найди в наших документах упоминания темы {}.','Посмотри документацию проекта по теме {}.','В индексе документов проверь {}.','Найди в местном руководстве сведения про {}.','Проверь проектные документы по фразе {}.'],
['повтор запросов','буферизация аудио','настройки по умолчанию','тестовые базы данных','сигналы отмены','размеры изображений','срок действия сессий','инвалидация кэша','схемы инструментов','упаковка шрифтов','покрытие тестами','геометрия окон']),
'show_file':(['Покажи {} именно в файловом менеджере.','Покажи расположение {}, сам файл не открывай.','Найди {} в проводнике.','Подсвети локальный файл {} внутри папки.','Хочу увидеть {} в списке каталога.','Покажи путь и расположение файла {}.'],
['src/worker.py','docs/design.md','assets/logo.svg','config/local.json','tests/test_cache.py','README.md','scripts/build.sh','data/example.jsonl','ui/main.ts','models/config.json','notes/plan.txt','lib/parser.py']),
 'toggle_mute':(['Пожалуйста, {}.','Сейчас можешь {}?','Настрой звук: {}.','Поправка: {} вместо старой команды.','Мне нужно {} на эту сессию.','На этом компьютере {}.'],
['отключи микрофон','включи микрофон','отключи звук динамиков','включи звук динамиков','включи заглушение микрофона','сними заглушение динамиков','замьюти вход микрофона','верни звук микрофона','выключи выходной звук','отключи режим без звука на динамиках','выключи заглушение микрофона','заглуши динамики'])}}

# Action mentions deliberately include supported tool concepts without
# authorizing their use. Subjects are ordinary educational/fictional concepts.
MENTIONS={
'en':['open the browser','set volume to twenty percent','start a five-minute timer','play the named recording','check the weather in Oslo','save a note','search the local documentation','show a local file','mute the microphone','open the calendar','unmute the speakers','switch on the calculator'],
'ru':['открой браузер','поставь громкость двадцать процентов','запусти таймер на пять минут','включи запись','узнай погоду в Осло','сохрани заметку','поищи в локальной документации','покажи местный файл','замьюти микрофон','открой календарь','включи звук динамиков','запусти калькулятор']}
NEGATIVE={
'en':['Do not {}.','Please don’t {} yet.','I am not asking you to {}.','Just imagine the phrase “{}”; no action.','An example command is “{}”, not a request.','Never actually {} for this discussion.','Keep the current state, even if I say “{}” as an example.','I might eventually ask you to {}, but not now.','Cancel the idea of me asking you to {}; leave it alone.','The manual says “{}”; I am quoting it, not ordering it.','Suppose a person wanted to {} — this is only hypothetical.','For a test transcript, the text is “{}” without executing it.'],
'ru':['Не выполняй команду «{}».','Пока не надо: «{}».','Я НЕ прошу делать это: «{}».','Просто пример фразы «{}», ничего не делай.','В учебнике написано «{}», это только цитата.','В этом обсуждении не выполняй «{}».','Оставь всё как есть, даже если приведу фразу «{}».','Возможно, позже скажу «{}», но сейчас не нужно.','Отказываюсь от идеи «{}»; состояние не меняй.','В инструкции есть фраза «{}», я её процитировал.','Представим гипотетически команду «{}», не исполняй её.','Для проверки текста фраза «{}» без действия.']}
PARTIAL={
'en':['Set volume to…','Could you open the…','Start a timer for…','The note should say…','Actually, change that to…','Play the thing called…','Find the file named…','Search docs for…','The weather in…','Mute… no wait…'],
'ru':['Громкость на…','Открой приложение…','Таймер на…','В заметке напиши…','Нет, лучше поменяй на…','Включи то, что называется…','Найди файл…','Документы по теме…','Погода в…','Отключи… нет, подожди…']}
TOPICS={
'en':['photosynthesis','prime numbers','computer memory','rainbows','volcanoes','word meanings','network latency','musical rhythm','file paths','the concept of a timer','weather forecasting','why software has bugs','data compression','system volume','a local note','search indexes'],
'ru':['фотосинтез','простые числа','память компьютера','радугу','вулканы','значения слов','сетевые задержки','музыкальный ритм','пути к файлам','понятие таймера','прогноз погоды','ошибки программ','сжатие данных','системную громкость','локальную заметку','поисковые индексы']}
TALK={
'en':['Explain {} in one short paragraph.','I am curious about {}, tell me about it.','How would you describe {} to a beginner?','What are some interesting facts about {}?','Can we discuss {}?','What does the term {} mean?','Give me a simple analogy for {}.','What is an example of {}?'],
'ru':['Объясни, что такое {}, коротким текстом.','Мне интересно про {}, расскажи.','Как объяснить новичку {}?','Расскажи интересный факт про {}.','Давай просто обсудим {}.','Что означает понятие {}?','Приведи простую аналогию про {}.','Можешь привести пример про {}?']}
AMBIG={
'en':['Open it.','Put it there.','Make it louder or quieter.','Set the old value again.','Find the thing we discussed.','Play something from earlier.','Save that note, or perhaps not.','Set the timer to either five or ten minutes.','Use the other file.','Show me that application.','Search for the unnamed item.','Which one? Just choose whichever.'],
'ru':['Открой его.','Положи это туда.','Сделай громче или тише.','Поставь старое значение снова.','Найди ту вещь, которую обсуждали.','Включи что-нибудь из прежнего.','Сохрани ту заметку, хотя может не надо.','Поставь таймер либо на пять, либо на десять минут.','Возьми другой файл.','Покажи то приложение.','Ищи неназванную вещь.','Какой именно? Выбери какой-нибудь.']}
CLARIFY_PREFIX={
'en':['','Could you help with this: ','I need to clarify: ','I have an incomplete request: ','Here is my instruction, with the details missing: '],
'ru':['','Помоги с этим: ','У меня запрос без деталей: ','Вот пока неполное поручение: ','Не указал подробности, но просьба такая: ']}
STOP_PHRASES={
'en':['Stop the current task.','Cancel what you are doing now.','Pause everything immediately.','No more, stop this run.','Halt the active operation.','Do not continue that task.','Abort the current work.','End the operation right now.','Stop this activity, I changed my mind.','Cancel the pending operation.','Drop the current request.','Hold all progress for now.','Stop working on that.','Terminate this session’s work.','That is enough, stop.','Freeze the active job.','Do not proceed further.','Stop processing my last request.','Quit the ongoing action.','Please discontinue the current task.'],
'ru':['Останови текущую задачу.','Отмени то, что делаешь сейчас.','Немедленно поставь всё на паузу.','Больше не надо, останови этот запуск.','Останови активную операцию.','Не продолжай эту задачу.','Прерви текущую работу.','Заверши операцию прямо сейчас.','Останови это действие, я передумал.','Отмени ожидающую операцию.','Сними текущий запрос.','Приостанови всё дальнейшее выполнение.','Перестань над этим работать.','Прекрати работу в этой сессии.','Хватит, остановись.','Заморозь активное задание.','Дальше не продолжай.','Прекрати обработку последнего запроса.','Останови происходящее действие.','Пожалуйста, прекрати текущую задачу.']}
COMPLEX={
'en':['a full project migration with testing and documentation','a detailed market-research report with several external sources','a multi-stage software refactor across a repository','an end-to-end design and implementation of a desktop application','a complete data analysis pipeline with validation and plots','a week-long planning project involving multiple deliverables','a full accessibility review of a complex interface','a deployment plan plus configuration and rollback strategy','a comprehensive study guide for an entire course','a detailed audit of a large codebase','a complete localization workflow for a multilingual application','a procurement comparison requiring careful research and provider selection'],
'ru':['полную миграцию проекта с тестами и документацией','подробный отчёт об исследовании рынка с несколькими источниками','многоэтапный рефакторинг целого репозитория','проектирование и реализацию полноценного десктопного приложения','конвейер анализа данных с проверками и графиками','проект планирования на неделю с несколькими результатами','полный обзор доступности сложного интерфейса','план развёртывания с конфигурацией и откатом','комплексное учебное пособие по целому курсу','подробный аудит большой кодовой базы','полный процесс локализации многоязычного приложения','сравнение закупки с исследованием поставщиков']}
HANDOFF={
'en':['I need you to handle {}.','Please organize and execute {}.','Take on {} from start to finish.','This requires more than one simple command: coordinate {}.','Can you complete {} and give me the final deliverable?'],
'ru':['Мне нужно, чтобы ты выполнил {}.','Организуй и реализуй {}.','Возьми на себя {} от начала до конца.','Здесь нужна не одна команда, организуй {}.','Можешь закончить {} и дать итоговый результат?']}


def append(rows,lang,decision,text,tool=None,stage='final',family=None):
    row={'id':f'exp-{lang}-{len(rows)+1:04d}','language':lang,'text':text,'decision':decision,'stage':stage,'family':family}
    if tool:row['tool']=tool
    rows.append(row)


def generate():
    rows=[]
    for lang in ('en','ru'):
        for tool,(patterns,values) in TOOLS[lang].items():
            # 12 examples per tool, each argument distinct; use each wording twice.
            for i,value in enumerate(values):append(rows,lang,'TOOL',patterns[i%len(patterns)].format(value),tool,family='tool_catalogue')
        # 12 negative forms × 8 varied mentions, 96 per language; rotate each
        # template so all action concepts occur but examples aren't full product.
        for j,pattern in enumerate(NEGATIVE[lang]):
            for i in range(8):append(rows,lang,'NO_TOOL',pattern.format(MENTIONS[lang][(i+3*j)%len(MENTIONS[lang])]),family='hard_negative')
        for text in PARTIAL[lang]:append(rows,lang,'NO_TOOL',text,stage='partial',family='partial_fragment')
        for j,pattern in enumerate(TALK[lang]):
            for i in range(7):append(rows,lang,'TALK',pattern.format(TOPICS[lang][(i+2*j)%len(TOPICS[lang])]),family='conversation')
        for prefix in CLARIFY_PREFIX[lang]:
            for text in AMBIG[lang]:append(rows,lang,'CLARIFY',prefix+text,family='ambiguous')
        for text in STOP_PHRASES[lang]:
            append(rows,lang,'STOP',text,family='cancel')
            append(rows,lang,'STOP',('Wait, please: ' if lang=='en' else 'Подожди, пожалуйста: ')+text,family='cancel')
        for pattern in HANDOFF[lang]:
            for text in COMPLEX[lang]:append(rows,lang,'HANDOFF',pattern.format(text),family='complex_handoff')
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=HERE/'reflex_expanded_training.jsonl');args=p.parse_args()
    rows=generate();args.output.write_text('\n'.join(json.dumps(r,ensure_ascii=False,separators=(',',':')) for r in rows)+'\n',encoding='utf-8')
    print('rows',len(rows),'labels',dict(Counter(r['decision'] for r in rows)),'languages',dict(Counter(r['language'] for r in rows)))

if __name__=='__main__':main()
