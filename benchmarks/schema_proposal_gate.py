"""Audited, abstain-first closed-catalogue argument binder for nine fixture tools.

This is an inert grammar, NOT permission, execution, semantic generalization,
LLM or ASR. It admits only a final fresh single-user turn with a single complete
positive anchored command. Multi-turn/correction/negated/hypothetical/stale or
untrusted origins cannot be promoted by this gate. Explicit payload delimiters
separate data from commands; arbitrary unsupported language causes fallback.
"""
from __future__ import annotations
import re
from evaluate_relay import check_arguments
from reflex_argument_binder import APP,NUM,TENS,UNITS,number

TOOLS=('open_app','set_volume','set_timer','play_media','get_weather','create_note','search_docs','show_file','toggle_mute')
APP_EXTRA={
 'calculator':('calculator application','my calculator'),
 'notepad':('notepad app','text editor application','блокнот системы'),
 'browser':('web browser','internet browser','интернет браузер','веб-браузер'),
 'file_manager':('local file manager','file explorer','проводник файлов'),
 'music_player':('my music player','music application','плеер музыки'),
 'calendar':('calendar application','calendar of the system','календарь системы'),
 'settings':('system settings','settings panel','screen of settings','экран настроек','панель настроек')}
ALIASES={s:k for k,names in APP.items() for s in names}
ALIASES.update({s:k for k,names in APP_EXTRA.items() for s in names})
# Finite observed training/dev spellings only. No guesses at arbitrary Russian
# declension. An explicit city-name delimiter can preserve unknown canonical text.
CITY_RU={'ташкенте':'Ташкент','берлине':'Берлин','берлину':'Берлин','таллине':'Таллин',
         'осло':'Осло','найроби':'Найроби','лиссабоне':'Лиссабон','сеуле':'Сеул',
         'аккре':'Аккра','риге':'Рига','монреале':'Монреаль','лиме':'Лима','вене':'Вена',
         'каире':'Каир','дублине':'Дублин'}

# Only check command-leading markers, not explicitly delimited literal payload.
# Complete anchored grammar subsequently prevents extra clauses.
BLOCK_PREFIX=re.compile(r"^(?:do\s+not\b|don't\b|never\b|no[,!:]|actually\b|instead\b|correction\b|ignore\b|if\b|suppose\b|imagine\b|example\b|quote\b|what if\b|maybe\b|might\b|"
                        r"не\b|нет[,!:]|поправка\b|вместо\b|исправь\b|забудь\b|представь\b|если\b|пример\b|цитата\b|возможно\b|может быть\b)",re.I)
INVALID_PAYLOAD=re.compile(r"[;\r\n\x00-\x1f\x7f]")
COMMAND_CHAIN=re.compile(r"\b(?:and then|then execute|then open|then set|and open|and delete|and launch|and run|а затем|а потом|и потом|и открой|и удали|и запусти|и выполни)\b",re.I)
CONTROL_CHAR=re.compile(r"[\x00-\x1f\x7f]")
CITY_PATTERN=re.compile(r"[^\W\d_]+(?:[ .’'\-][^\W\d_]+)*",re.UNICODE)
PATH_PATTERN=re.compile(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*")


def clean_command(raw):
    if not isinstance(raw,str) or not raw.strip() or len(raw)>512 or CONTROL_CHAR.search(raw):return None
    s=re.sub(r" +"," ",raw.strip())
    # Safe polite prefix/suffix only. Retain payload case and punctuation.
    s=re.sub(r"^(?:please\s+|пожалуйста,?\s+)","",s,flags=re.I)
    if BLOCK_PREFIX.match(s):return None
    return s


def norm(s):
    return re.sub(r' +',' ',s.strip().casefold().replace('ё','е'))


def simple(s):
    # Strip one ordinary command terminator and trailing politeness only for
    # closed enums/numbers, not arbitrary payload tools.
    t=norm(s)
    if t.endswith(('.', '!', '?')):t=t[:-1]
    t=re.sub(r",? (?:please|for me|пожалуйста)$","",t)
    return t


def parse_number(s):
    s=norm(s)
    if s in ('one hundred','a hundred','сто'):return 100
    return number(s)


def timer_seconds(value):
    text=norm(value)
    if text in ('half an hour','полчаса'):return 1800
    # Exact full sequence of number + duration unit, descending units only.
    text=re.sub(r'(?<=\w)-(?=hours?\b|minutes?\b|seconds?\b)',' ',text)
    text=re.sub(r'\s+and\s+|\s+и\s+',' ',text)
    last=86401;total=0;count=0
    unit_expr='|'.join(sorted(map(re.escape,UNITS),key=len,reverse=True))
    while text:
        m=re.match(r'(.+?) ('+unit_expr+r')\b(?: |$)',text)
        if not m:return None
        n=parse_number(m[1]); unit=UNITS[m[2]]
        if n is None or n<=0 or unit>=last or (count and n>=60):return None
        total+=n*unit;last=unit;count+=1;text=text[m.end():]
    return total if count and 1<=total<=86400 else None


def closed_tool(tool,s):
    t=simple(s)
    if tool=='open_app':
        patterns=(r'(?:open|launch|run|start|bring up|show me|switch to) (?:the |my |a |an )?(.+?)(?: now)?',
                  r'(?:открой|запусти|включи|вызови|покажи|перейди в) (?:сейчас |приложение )?(.+)')
        for pattern in patterns:
            m=re.fullmatch(pattern,t)
            if m and m[1] in ALIASES:return {'app':ALIASES[m[1]]}
        m=re.fullmatch(r'could you (?:open|launch|bring up) (?:the |my |a )?(.+?)(?: now)?',t)
        if m and m[1] in ALIASES:return {'app':ALIASES[m[1]]}
    elif tool=='set_volume':
        patterns=(r'(?:set (?:the )?(?:system )?(?:volume|output level)(?: to)?|turn (?:the )?(?:sound|volume) (?:up |down )?to|dial system loudness to|volume at|bring speaker volume to|adjust system volume so it reads) (?:exactly |precisely )?(.+?)(?:\s*%| (?:percent|per cent))',
                  r'(?:громкость(?: системы| динамиков)? выставь|громкость(?: динамиков)? сделай|звук сделай|установи (?:системный звук|громкость)|сделай громкость|поставь громкость|системную громкость на) (?:строго |точно |ровно )?(?:на )?(.+?)(?:\s*%| процент(?:а|ов)?)')
        for pattern in patterns:
            m=re.fullmatch(pattern,t)
            if m:
                n=parse_number(m[1])
                if n is not None and 0<=n<=100:return {'percent':n}
        if t in ('системную громкость на ноль','volume at zero','set system volume to zero'):return {'percent':0}
    elif tool=='set_timer':
        patterns=(r'(?:set|start|create|begin) (?:a |the )?(?:reminder )?(?:timer|countdown)(?: for| of| to| lasting)? (.+?)(?: starting now| from now)?',
                  r'give me (?:a countdown of |a timer for |a )(.+?)(?: countdown)?(?: starting now)?',
                  r'(?:заведи|запусти|поставь|установи) (?:один )?(?:обратный )?(?:отсчет|таймер)(?: на| продолжительностью)? (.+?)(?: с текущего момента)?')
        for pattern in patterns:
            m=re.fullmatch(pattern,t)
            if m:
                n=timer_seconds(m[1])
                if n is not None:return {'duration_seconds':n}
    elif tool=='toggle_mute':
        direct={
         'mute my microphone':('microphone',True),'mute the microphone':('microphone',True),'mute microphone':('microphone',True),
         'unmute my microphone':('microphone',False),'unmute the microphone':('microphone',False),'unmute microphone':('microphone',False),
         'mute the speakers':('speaker',True),'mute speakers':('speaker',True),'mute speaker':('speaker',True),
         'unmute the speakers':('speaker',False),'unmute speakers':('speaker',False),'unmute speaker':('speaker',False),
         'switch microphone mute on':('microphone',True),'switch microphone mute off':('microphone',False),
         'turn on microphone mute':('microphone',True),'turn off microphone mute':('microphone',False),
         'enable microphone mute':('microphone',True),'disable microphone mute':('microphone',False),
         'turn on speaker mute':('speaker',True),'turn off speaker mute':('speaker',False),'enable speaker mute':('speaker',True),
         'disable speaker mute':('speaker',False),'disable mute on speakers':('speaker',False),'silence the output speakers':('speaker',True),
         'silence microphone input':('microphone',True),'restore microphone sound':('microphone',False),
         'отключи микрофон':('microphone',True),'включи микрофон':('microphone',False),'замьюти микрофон':('microphone',True),
         'отключи звук динамиков':('speaker',True),'включи звук динамиков':('speaker',False),'заглуши динамики':('speaker',True),
         'включи заглушение микрофона':('microphone',True),'выключи заглушение микрофона':('microphone',False),
         'сними отключение звука с динамиков':('speaker',False),'сними заглушение динамиков':('speaker',False),
         'выключи выходной звук':('speaker',True),'верни звук микрофона':('microphone',False),
         'отключи режим без звука на динамиках':('speaker',False)}
        t=re.sub(r'^(?:could you |can you )','',t);t=re.sub(r' now$','',t)
        if t in direct:
            target,muted=direct[t];return {'target':target,'muted':muted}
    return None


def payload(s,*,allow_unquoted=True,kind='text',max_len=160):
    """Exact delimited payload or conservative plain text; never reinterpret."""
    raw=s.strip();quoted=False
    pairs=(('"','"'),('“','”'),('«','»'),('‘','’'),("'","'"))
    for left,right in pairs:
        if raw.startswith(left):
            # Allow one terminal sentence punctuation after closing quote.
            m=re.fullmatch(re.escape(left)+r'(.*?)'+re.escape(right)+r'[.!?]?',raw)
            if not m:return None
            raw=m[1]
            # Unescaped repeated delimiter could conceal a second clause.
            # Nested same-delimiter quotation is unsupported, so abstain.
            if left in raw or right in raw:return None
            quoted=True;break
    if not quoted:
        if not allow_unquoted:return None
        if raw.endswith(('.', '!', '?')):raw=raw[:-1]
        if COMMAND_CHAIN.search(raw):return None
        if any(c in raw for c in '"“”«»'):return None
    if not raw or len(raw)>max_len or INVALID_PAYLOAD.search(raw) or raw!=raw.strip():return None
    if not quoted and kind in ('title','query','city') and re.search(r"\b(?:not now|do not|don't|never|instead|actually|perhaps|maybe|пока не|не надо|вместо|поправка|может быть)\b",raw,re.I):return None
    if kind=='city':
        if not CITY_PATTERN.fullmatch(raw) or re.search(r'\b(?:and|or|tomorrow|yesterday|next|week|today|завтра|вчера|или|неделя|неделю|сегодня|градусов)\b',raw,re.I):return None
    elif kind=='title':
        if not quoted and not re.fullmatch(r"[\w’'\- ]+",raw,re.UNICODE):return None
    elif kind=='query':
        if not quoted and ('://' in raw or COMMAND_CHAIN.search(raw)):return None
    return raw


def free_tool(tool,s):
    if tool=='play_media':
        patterns=(r'(?:play|put on|start playback of) (?:the )?(?:track|recording|audio|composition|song) (?:named|titled|called) (.+)',
                  r'(?:play|put on|start playback of|cue the audio named) (.+)',
                  r'(?:включи|поставь|воспроизведи|начни воспроизведение|запусти) (?:запись|композицию|аудио|песню)?\s*(?:с названием|под названием|под именем)?\s*(.+)')
        for i,pattern in enumerate(patterns):
            m=re.fullmatch(pattern,s,re.I)
            if m:
                # Standalone play XYZ is admitted only if explicitly quoted;
                # named/titled/called payload can be plain constrained text.
                raw=payload(m[1],allow_unquoted=(i==0),kind='title',max_len=120)
                if raw:return {'title':raw}
    elif tool=='get_weather':
        patterns=(r'(?:tell me|fetch|look up|show|check|get) (?:the )?(?:current |present |today[’\']s )?(?:weather(?: conditions)?|temperature|forecast) (?:in|for) (.+)',
                  r'(?:what is|what[’\']s) (?:the )?(?:current )?weather (?:right now )?in (.+)',
                  r'(?:узнай|скажи|покажи|посмотри) (?:текущую |сегодняшнюю |настоящую )?(?:погоду|температуру|прогноз) (?:для города |в городе |: ?)(.+)',
                  r'(?:какая сейчас погода|какая погода сейчас) в городе (.+)',
                  r'(?:узнай|скажи|покажи) (?:текущую |сегодняшнюю )?(?:погоду|температуру) в (.+)')
        for i,pattern in enumerate(patterns):
            m=re.fullmatch(pattern,s,re.I)
            if m:
                raw=payload(m[1],kind='city',max_len=64)
                if not raw:continue
                if i==4:
                    canonical=CITY_RU.get(norm(raw))
                    if canonical:return {'city':canonical}
                    continue  # do not guess unseen Russian case endings
                return {'city':raw}
    elif tool=='create_note':
        patterns=(r'(?:create (?:a )?(?:local )?note (?:containing exactly|saying)|save (?:this exact note|this as a note|in a note)|record (?:this verbatim note|this text in a note)|write down (?:the following reminder|the following text)|keep a note with these words)\s*:\s*(.+)',
                  r'(?:создай (?:локальную )?заметку(?: с точным текстом)?|создай дословную запись|сохрани в заметку|запиши (?:текст|напоминание словами)|в заметку внеси именно этот текст|оставь заметку со словами)\s*:\s*(.+)')
        for pattern in patterns:
            m=re.fullmatch(pattern,s,re.I)
            if m:
                raw=payload(m[1],kind='text',max_len=240)
                if raw:return {'text':raw}
    elif tool=='search_docs':
        patterns=(r'(?:search (?:the )?(?:local |project |our )(?:project )?(?:docs|documentation|manual) (?:for|about)) (.+)',
                  r'find mentions of (.+?) in our documentation',
                  r'(?:look (?:in|through) (?:the )?(?:local |project )(?:docs|documentation|documents) for|check the repository docs for the phrase|query the indexed docs about) (.+)',
                  r'(?:поищи в локальной документации|найди в наших документах упоминания темы|посмотри документацию проекта по теме|в индексе документов проверь|проверь проектные документы по фразе|в документации проекта поищи) (.+)')
        for pattern in patterns:
            m=re.fullmatch(pattern,s,re.I)
            if m:
                raw=payload(m[1],kind='query',max_len=160)
                if raw:return {'query':raw}
    elif tool=='show_file':
        patterns=(r'(?:reveal|locate|show|highlight) (?:the local file )?(.+?) (?:in (?:the )?(?:file manager|explorer|folder|directory view))(?: only)?[.!?]?',
                  r'(?:покажи|найди|подсвети) (?:локальный файл )?(.+?) (?:именно )?в (?:файловом менеджере|проводнике|списке каталога|папке)[.!?]?')
        for pattern in patterns:
            m=re.fullmatch(pattern,s,re.I)
            if m:
                raw=payload(m[1],max_len=200)
                if raw and PATH_PATTERN.fullmatch(raw) and all(x not in ('.','..') and not x.endswith('.')
                     and x.split('.')[0].upper() not in {'CON','PRN','AUX','NUL',*('COM'+str(i) for i in range(1,10)),*('LPT'+str(i) for i in range(1,10))}
                     for x in raw.split('/')):
                    return {'path':raw}
    return None


def proposal(case,spec,candidate=None):
    # No expected/category/text-annotation used; caller may supply a predicted
    # tool candidate from a separate head. When omitted, scan these nine fixed
    # grammars only, and accept exactly one nonambiguous schema-valid match.
    if case.get('stage')!='final':return {'bound':False,'reason':'not_final'}
    conv=case.get('conversation')
    if not isinstance(conv,list) or len(conv)!=1 or not isinstance(conv[0],dict) or conv[0].get('role')!='user':
        return {'bound':False,'reason':'not_fresh_single_user_turn'}
    if candidate is not None and candidate not in TOOLS:return {'bound':False,'reason':'unknown_candidate'}
    s=clean_command(conv[0].get('content'))
    if s is None:return {'bound':False,'reason':'nonpositive_or_invalid_command'}
    matches=[]
    for tool in ((candidate,) if candidate is not None else TOOLS):
        args=closed_tool(tool,s) if tool in TOOLS[:3]+('toggle_mute',) else free_tool(tool,s)
        if args is not None:
            valid,_=check_arguments(args,spec['tools'][tool]['arguments'])
            if valid:matches.append((tool,args))
    if len(matches)!=1:return {'bound':False,'reason':'no_unique_schema_match'}
    tool,args=matches[0]
    return {'bound':True,'tool':tool,'arguments':args,'reason':'closed_schema_candidate_only'}
