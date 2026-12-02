"""Fictional monitoring fixtures for local demonstrations only; no network access."""
from datetime import datetime, date, timedelta, time
from zoneinfo import ZoneInfo

TZ = ZoneInfo('America/New_York')
IDS = tuple(range(9001, 9009))

def now(): return datetime.now(TZ)
def pid(uid): return f'RS-DEMO-{uid-9000:02d}'
def phase(uid): return 'phase1' if uid < 9005 else 'phase2'
def enrollment(uid): return datetime.combine(now().date()-timedelta(days=12+(uid%4)), time(8), TZ)
def stamp(d,h,m=0): return datetime.combine(d,time(h,m),TZ)
def day(uid,d):
    n=(d-enrollment(uid).date()).days
    slots=[]; events=[]; points=[]
    for i,h in enumerate((8,10,12,14,16,18),1):
        t=stamp(d,h)
        if t<enrollment(uid) or t>now(): continue
        slots.append({'slot':i,'scheduled_at':t.isoformat()})
        completed=(uid!=9008 and (i<=2 if uid==9007 else (i+n+uid)%7!=0))
        at=t+timedelta(minutes=4)
        if not completed or at>now(): continue
        events.append({'kind':'ema','at':at.isoformat(),'status':'completed','ema_type':'scheduled_check_in','slot':i})
        sent=(i+n+uid)%3==0
        distress=(uid==9006 and i==3)
        sent=sent and not distress
        push=at+timedelta(seconds=2) if sent else None
        receipt=push+timedelta(seconds=12) if push and i%2==0 and uid!=9005 else None
        error='Simulated delivery failure' if sent and uid==9005 and i==3 else ''
        if error: receipt=None
        e={'kind':'decision','at':at.isoformat(),'send_prompt':sent,'distress_flag_active':distress,'suppression_reason':'distress_active' if distress else '' ,'trigger_reason':'distress' if distress else 'eligible' if sent else 'below threshold','observed_mssd':0.8 if sent else 0.3,'user_threshold':0.6,'push_sent_at':push.isoformat() if push and not error else None,'device_received_at':receipt.isoformat() if receipt else None,'delivery_error':error,'delivery_status':'failed' if error else 'sent' if sent else 'not_sent','slot':i}
        events.append(e); points.append({'at':at.isoformat(),'observed_mssd':e['observed_mssd'],'threshold':0.6,'trigger_reason':e['trigger_reason']})
    return {'local_date':d.isoformat(),'study_day':n,'day_start':stamp(d,0).isoformat(),'slots':slots,'events':events,'wear':{'has_data':False},'sync':{'observed':False},'mssd':points}

def timeline(user_id,local_date=None,days=1):
    end=date.fromisoformat(str(local_date)) if local_date else now().date()
    result=[day(int(user_id),end-timedelta(days=i)) for i in reversed(range(days))]
    if days==1: return {**result[0],'enrolled_at':enrollment(int(user_id)).isoformat()}
    return {'days':result,'enrolled_at':enrollment(int(user_id)).isoformat()}

def counts(d):
    return len(d['slots']),sum(e['kind']=='ema' for e in d['events']),sum(e['kind']=='decision' and bool(e['push_sent_at']) for e in d['events'])
def history(uid): return [day(uid,enrollment(uid).date()+timedelta(days=i)) for i in range((now().date()-enrollment(uid).date()).days+1)]
def alerts():
    rows=[{'participant_id':pid(u),'severity':'warning','rule_id':rule,'fired_at':now().isoformat()} for u,rule in [(9007,'low_adherence'),(9008,'missing_push_token')]]
    return {'open':len(rows),'alerts':rows}
def grid(metric='slots_covered',phase='all'):
    rows=[]; study_days=list(range(16))
    for uid in IDS:
        if phase!='all' and phase!=globals()['phase'](uid): continue
        hist=history(uid); data=[counts(d) for d in hist]; risk=3 if uid==9008 else 2 if uid==9007 else 0
        vals={'slots_covered':[c for s,c,p in data],'ema_scheduled_n':[s for s,c,p in data],'delivered_n':[p for s,c,p in data],'completeness_mean':[1.0 if c else None for s,c,p in data]}
        rows.append({'user_id':uid,'participant_id':pid(uid),'phase':globals()['phase'](uid),'enrolled_at':enrollment(uid).isoformat(),'study_day_now':len(hist)-1,'risk_score':risk,'risk_components':{'low_adherence':risk},'values':vals.get(metric,vals['slots_covered']),'local_dates':[d['local_date'] for d in hist],'run_in':[i<2 for i in range(len(hist))],'covered':[c for s,c,p in data],'reminded':[0 for s,c,p in data],'silent':[s-c for s,c,p in data],'alert':[risk>0]*len(hist)})
    return {'rows':rows,'study_days':study_days,'n_participants':len(rows)}
def status(): return [{'user_id':u,'participant_id':pid(u),'has_push_token':u!=9008} for u in IDS]
def participant(user_id):
    u=int(user_id); hist=history(u); data=[counts(d) for d in hist]; s=sum(x[0] for x in data); c=sum(x[1] for x in data)
    row=next(r for r in grid()['rows'] if r['user_id']==u)
    completed=[e['at'] for d in hist for e in d['events'] if e['kind']=='ema']
    return {'participant_id':pid(u),'participant':{**row,'slot_coverage_rate':c/s if s else None,'slot_coverage_num':c,'slot_coverage_den':s,'last_ema_at':max(completed,default=None)},'daily':[{'delivered_n':x[2]} for x in data],'alerts':[a for a in alerts()['alerts'] if a['participant_id']==pid(u)]}
def funnel(user_id):
    ev=[e for d in history(int(user_id)) for e in d['events'] if e['kind']=='decision']
    return {'stages':[{'stage':k,'n':v} for k,v in [('selected',sum(e['send_prompt'] for e in ev)),('sent',sum(bool(e['push_sent_at']) for e in ev)),('opened',sum(bool(e['device_received_at']) for e in ev))]]}
def cohort(phase='all'):
    users=[u for u in IDS if phase=='all' or globals()['phase'](u)==phase]; data=[counts(d) for u in users for d in history(u)]; s=sum(x[0] for x in data); c=sum(x[1] for x in data)
    return {'available':True,'as_of':now().isoformat(),'n_participants':len(users),'n_active':len(users),'benchmarks':{'slot_coverage':{'value':c/s if s else None,'numerator':c,'denominator':s},'prompt_response':{'measurable':False},'retention':{'measurable':False}},'integrity':{}}
