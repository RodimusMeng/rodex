"""Opt-in profile-wide monetary reservation at the existing API boundary.

No scientific program, model context, or provider choice is changed. An
unreported dispatched request remains reserved until reconciliation. Prices
are operator-supplied; never infer a vendor's invoice from token counts.
"""
from pathlib import Path
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from datetime import datetime, timezone, timedelta
from contextlib import contextmanager
import fcntl,json,os,time,uuid

UNIT=Decimal(1000000)  # integral millionths of the selected currency
POLICY='API_COST_POLICY.json'
def _read(path):
 return json.loads(Path(path).read_text())
def _atomic(path,v):
 p=Path(path);t=p.with_name('.'+p.name+'.'+str(os.getpid())+'.'+uuid.uuid4().hex);t.write_text(json.dumps(v,indent=2)+'\n');t.chmod(0o600);t.replace(p)
def _money(x):
 v=Decimal(str(x))
 if not v.is_finite() or v<0:raise ValueError('Invalid API cost rate or budget')
 return v
def _micro(x):
 return int((x*UNIT).to_integral_value(rounding=ROUND_CEILING))
def read_policy(profile,target):
 p=Path(profile)/POLICY
 if not p.is_file():return None
 d=_read(p)
 if not d.get('enabled'):return None
 if d.get('account_id')!=target.get('account_id') or d.get('provider')!=target.get('provider') or d.get('model')!=target.get('model'):
  raise ValueError('API cost policy is not for the configured provider/model/account')
 for k in ('uncached_input_per_million','cached_input_per_million','output_per_million','cache_write_surcharge_per_million'):
  _money(d[k])
 if not _money(d['daily_budget']) or not isinstance(d.get('currency'),str) or not d['currency']:raise ValueError('An explicit positive daily budget and currency are required')
 for k in ('maximum_billable_input_tokens','maximum_billable_output_tokens'):
  if type(d[k]) is not int or d[k]<=0:raise ValueError('Require a documented route billing token ceiling')
 if type(d.get('billing_day_utc_offset_minutes')) is not int or not -720<=d['billing_day_utc_offset_minutes']<=840:raise ValueError('Invalid cost accounting day offset')
 return d
def _day(d,now=None):
 return datetime.fromtimestamp(time.time() if now is None else now,tz=timezone(timedelta(minutes=d['billing_day_utc_offset_minutes']))).date().isoformat()
def _rates(d):return {k:str(d[k]) for k in ('uncached_input_per_million','cached_input_per_million','output_per_million','cache_write_surcharge_per_million')}
def actual_cost(usage,rates):
 if not isinstance(usage,dict):return None
 i,o=usage.get('input_tokens'),usage.get('output_tokens')
 if type(i) is not int or type(o) is not int or i<0 or o<0:return None
 h=usage.get('input_tokens_details') or {}
 cached=h.get('cached_tokens',usage.get('cached_input_tokens'))
 if cached is None:cached=0 # conservative when the provider omits cache attribution
 if type(cached) is not int or not 0<=cached<=i:return None
 writes=h.get('cache_write_tokens',usage.get('cache_write_input_tokens'))
 if writes is None:
  # If the route charges an explicit surcharge and omits the attribution,
  # conservatively assume every input token incurred it.
  writes=i if _money(rates['cache_write_surcharge_per_million']) else 0
 if type(writes) is not int or not 0<=writes<=i:return None
 value=Decimal(i-cached)*_money(rates['uncached_input_per_million'])+Decimal(cached)*_money(rates['cached_input_per_million'])+Decimal(o)*_money(rates['output_per_million'])+Decimal(writes)*_money(rates['cache_write_surcharge_per_million'])
 return int(value.to_integral_value(rounding=ROUND_CEILING))
def worst_reservation(d):
 # One token charged at a price per million is that price in micro-currency.
 # Never assume cache hits or that a large output is unlikely.
 r=_rates(d);i=Decimal(d['maximum_billable_input_tokens']);o=Decimal(d['maximum_billable_output_tokens'])
 return int((i*(max(_money(r['uncached_input_per_million']),_money(r['cached_input_per_million']))+_money(r['cache_write_surcharge_per_million']))+o*_money(r['output_per_million'])).to_integral_value(rounding=ROUND_CEILING))
@contextmanager
def _lock(root):
 root.mkdir(mode=0o700,exist_ok=True)
 with (root/'ledger.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  yield
def _ledger(root,day,currency):
 p=root/(day+'.json')
 d=_read(p) if p.is_file() else dict(day=day,currency=currency,billed_micro=0,unreconciled_micro=0,pending={},settled_count=0,format=2)
 if d['currency']!=currency:raise ValueError('Cannot mix currencies in the same budget ledger')
 return p,d
def try_reserve(profile,target,*,now=None):
 """One atomic attempt, no network. Return reservation, None if disabled,
 or False when the explicitly specified financial limit has no space."""
 profile=Path(profile);d=read_policy(profile,target)
 if d is None:return None
 root=profile/'api_cost_ledger';day=_day(d,now);budget=_micro(_money(d['daily_budget']));amount=worst_reservation(d)
 with _lock(root):
  p,l=_ledger(root,day,d['currency'])
  used=l['billed_micro']+l['unreconciled_micro']+sum(v['reserved_micro'] for v in l['pending'].values())
  if used+amount>budget:return False
  uid=uuid.uuid4().hex
  item=dict(id=uid,day=day,currency=d['currency'],reserved_micro=amount,rates=_rates(d),provider=target['provider'],account_id=target['account_id'],model=target['model'],at=time.time())
  l['pending'][uid]=item;_atomic(p,l)
  return dict(item,ledger=str(p))
def reserve(profile,target):
 if profile is None:return None
 profile=Path(profile);started=time.monotonic();wait=None
 try:
  while True:
   result=try_reserve(profile,target)
   if result is not False:
    if result:result['wait_s']=time.monotonic()-started
    return result
   root=profile/'api_cost_ledger';wait=root/('wait_'+str(os.getpid())+'.json')
   _atomic(wait,dict(state='waiting_for_daily_api_budget',pid=os.getpid(),at=time.time(),account_id=target.get('account_id'),http_dispatched=False))
   time.sleep(30)
 finally:
  if wait is not None:wait.unlink(missing_ok=True)
def settle(reservation,usage,dispatched):
 if not reservation:return None
 p=Path(reservation['ledger']);root=p.parent;uid=reservation['id']
 with _lock(root):
  _,l=_ledger(root,reservation['day'],reservation['currency'])
  # O(in-flight) summary, never reread/rewrite all completed day receipts.
  # Receipt first, atomic summary second: a crash leaves a conservative
  # pending reservation. Re-entering settlement applies the same receipt
  # exactly once; a removed pending key is an immutable applied result.
  folder=root/reservation['day'];folder.mkdir(mode=0o700,exist_ok=True)
  receipt=folder/(uid+'.json')
  item=l['pending'].get(uid)
  if not item:
   if receipt.is_file():return _read(receipt)
   raise ValueError('Unbound API budget reservation')
  if any(item[k]!=reservation[k] for k in ('id','day','currency','reserved_micro','rates','account_id','provider','model')):raise ValueError('Unbound API budget reservation')
  if receipt.is_file():
   result=_read(receipt)
   if result['id']!=uid or result['reserved_micro']!=item['reserved_micro'] or result['day']!=item['day']:raise ValueError('Changed prepared cost settlement')
  else:
   cost=actual_cost(usage,item['rates']) if dispatched else 0
   if cost is None:
    value=item['reserved_micro'];state='unreconciled_provider_usage'
   else:
    value=cost;state='reported_usage' if dispatched else 'not_dispatched'
   result=dict(id=uid,state=state,cost_micro=value,reserved_micro=item['reserved_micro'],day=item['day'],currency=item['currency'],http_dispatched=bool(dispatched),at=time.time())
   _atomic(receipt,result)
  if result['state']=='unreconciled_provider_usage':l['unreconciled_micro']+=result['cost_micro']
  else:l['billed_micro']+=result['cost_micro']
  del l['pending'][uid];l['settled_count']+=1;_atomic(p,l);return result
