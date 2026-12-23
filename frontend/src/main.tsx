import {useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import {ArrowUpRight, BookOpen, CalendarDays, Check, CircleUserRound, FileSignature, LoaderCircle, Menu, MessageSquare, Plane, Plus, Send, X} from 'lucide-react'
import {Answer, type Result} from './Answer'
import './style.css'
import {Account} from './Account'
import {ServiceStatus} from './ServiceStatus'

type Turn = {id:string; question:string; resolved?:string; result?:Result; error?:string}
type Chat = {id:string; title:string; turns?:Turn[]}

async function requestChat(username:string, path:string, body?:object){
  const response = await fetch('/chats'+path,{
    method:body?'POST':'GET', cache:'no-store',
    headers:{'X-Account':username,'Content-Type':'application/json'},
    body:JSON.stringify(body)
  })
  if(response.status===401) location.reload()
  if(!response.ok){
    const data = await response.json().catch(()=>null)
    const id = response.headers.get('X-Request-ID')
    const detail = typeof data?.detail==='string'?data.detail:'Request failed.'
    throw new Error(detail+(id?' Reference '+id.slice(0,12):''))
  }
  return response.json()
}
function explain(error:unknown){
  return error instanceof Error && error.name==='Error'?error.message:'Cannot reach ClauseCheck. Check the connection and retry.'
}
const suggestions = [
  {icon:FileSignature, text:'How long do I have to accept my offer?'},
  {icon:Plane, text:'How do I request a travel advance?'},
  {icon:CalendarDays, text:'Who approves my leave request?'}
]

function App({username,logout}:{username:string;logout:()=>void}){
  const api = (path:string, body?:object)=>requestChat(username,path,body)
  const [chats,setChats] = useState<Chat[]>([])
  const [active,setActive] = useState('')
  const [draft,setDraft] = useState('')
  const [busy,setBusy] = useState(false)
  const [loading,setLoading] = useState(true)
  const [failure,setFailure] = useState('')
  const drawer = useRef<HTMLDialogElement>(null)
  const input = useRef<HTMLTextAreaElement>(null)
  const last = useRef<HTMLDivElement>(null)
  const turns = chats.find(c=>c.id===active)?.turns
  useEffect(()=>{last.current?.scrollIntoView({block:'start'})},[turns])

  async function restore(){
    setLoading(true)
    setFailure('')
    try {
      const list:Chat[] = await api('')
      const recent = list.find(c=>c.id===sessionStorage.getItem('clausecheck.active'))
      if(recent){
        recent.turns = await api('/'+recent.id)
        setActive(recent.id)
      }
      setChats(list)
    } catch (error) { setFailure(explain(error)) }
    finally { setLoading(false) }
  }
  useEffect(()=>{void restore()},[])

  async function select(id:string){
    if(loading) return
    const chat = chats.find(c=>c.id===id)
    if(chat && !chat.turns){
      setLoading(true)
      try {
        const saved = await api('/'+id)
        setChats(old=>old.map(c=>c.id===id?{...c,turns:saved}:c))
      } catch (error) {setFailure(explain(error));drawer.current?.close();return}
      finally {setLoading(false)}
    }
    sessionStorage.setItem('clausecheck.active',id)
    setActive(id)
    setDraft('')
    drawer.current?.close()
    input.current?.focus()
  }

  async function send(question:string, retry=false){
    question = question.trim()
    if(!question || busy || loading || failure) return
    const id = active || crypto.randomUUID()
    sessionStorage.setItem('clausecheck.active',id)
    const request = retry ? turns!.at(-1)!.id : crypto.randomUUID()
    const previous = retry ? turns!.slice(0,-1) : turns || []
    function update(turn:Turn){
      setChats(old=>[{id,title:previous[0]?.question||question,turns:[...previous,turn]},...old.filter(c=>c.id!==id)])
    }
    setActive(id)
    setBusy(true)
    if(!retry) setDraft('')
    update({id:request,question})
    try {
      update(await api('/'+id+'/messages',{id:request,question}))
    } catch (error) {
      update({id:request,question,error:explain(error)})
    } finally {setBusy(false)}
  }

  const sidebar = <div className="flex h-full flex-col bg-[#0c1e33] px-4 py-6 text-white">
    <div className="mb-9 flex items-center gap-3 px-2 text-[22px] font-bold tracking-tight">
      <Check className="size-8 rounded-lg bg-[#7deade] p-1 text-ink" strokeWidth={3.4}/>ClauseCheck
      <button className="ml-auto md:hidden" aria-label="Close menu" onClick={()=>drawer.current?.close()}><X size={20}/></button>
    </div>
    <button className="flex items-center justify-center gap-2 rounded-xl bg-[#00877e] py-3 font-semibold hover:bg-sea" onClick={()=>select('')}><Plus size={20}/>New chat</button>
    <h2 className="mt-9 mb-3 px-3 text-sm font-medium text-slate-300">Recent</h2>
    <nav className="flex-1 overflow-auto">
      {!chats.length && <p className="px-3 text-sm text-slate-400">No chats yet</p>}
      {chats.map(c=><button key={c.id} aria-current={active===c.id} onClick={()=>select(c.id)}
        className="mb-1 flex w-full items-center gap-3 rounded-lg p-3 text-sm hover:bg-white/10 aria-[current=true]:bg-[#23465d]">
        <MessageSquare size={17}/><span className="truncate">{c.title}</span>
      </button>)}
    </nav>
    <div className="flex items-center gap-3 border-t border-white/15 px-2 pt-5 text-sm"><CircleUserRound size={30} className="text-teal-200"/>
      <div className="min-w-0 flex-1 truncate">{username}</div>
      <button onClick={logout} className="shrink-0 py-2 text-teal-200 hover:underline">Sign out</button>
    </div>
  </div>

  return <div className="flex h-dvh">
    <aside className="hidden w-64 shrink-0 md:block">{sidebar}</aside>
    <dialog aria-label="Chats" ref={drawer} className="h-dvh w-72">{sidebar}</dialog>
    <main className="flex min-w-0 flex-1 flex-col">
      <header className="flex items-center gap-3 border-b border-slate-200 px-5 py-5 sm:px-8">
        <button aria-label="Open menu" className="md:hidden" onClick={()=>drawer.current?.showModal()}><Menu/></button>
        <h1 className="text-xl font-semibold tracking-tight">Policy assistant</h1>
        <span className="ml-auto hidden items-center gap-2 text-sm text-slate-500 lg:flex"><BookOpen size={17}/>Employee Policy Manual</span>
        <ServiceStatus/>
      </header>
      <section aria-label="Conversation" className="flex-1 overflow-y-auto">
        <div className="mx-auto flex min-h-full max-w-3xl flex-col gap-10 px-5 py-8 break-words sm:px-8">
          {failure ? <p role="alert">{failure} <button className="text-sea underline" onClick={restore}>Retry</button></p> :
          loading ? <p role="status">Loading chats…</p> : !turns && <div className="m-auto w-full max-w-lg py-3">
            <Check className="mx-auto mb-5 size-12 rounded-2xl bg-teal-100 p-2 text-sea" strokeWidth={3}/>
            <h2 className="text-center text-2xl font-semibold tracking-tight sm:text-3xl">What would you like to check?</h2>
            <p className="mt-2 mb-7 text-center text-slate-500">Ask a question about the employee policy manual.</p>
            {suggestions.map(({text,icon:Icon})=><button key={text} disabled={busy} onClick={()=>send(text)}
              className="mb-3 flex w-full items-center gap-3 rounded-xl border border-slate-200 p-4 text-left text-sm font-medium hover:border-teal-400 hover:bg-teal-50">
              <Icon size={19} className="text-sea"/>{text}<ArrowUpRight size={17} className="ml-auto text-slate-500"/>
            </button>)}
          </div>}
          {turns?.map((turn,i)=><div key={turn.id} ref={i===turns.length-1?last:null} className="scroll-mt-6">
            <p className="mb-7 ml-auto w-fit max-w-[88%] rounded-2xl rounded-br-sm bg-[#d9f7f3] px-5 py-3 leading-7 whitespace-pre-wrap">{turn.question}</p>
            {turn.resolved && turn.resolved!==turn.question && <p className="mb-4 text-sm text-slate-600">Understood as “{turn.resolved}”</p>}
            {turn.result?<Answer result={turn.result}/>:turn.error?
              <div role="alert">{turn.error} {i===turns.length-1 && <button disabled={busy} className="font-medium text-sea underline" onClick={()=>send(turn.question,true)}>Retry</button>}</div>:
              <p role="status" className="flex items-center gap-2 text-sea"><LoaderCircle className="motion-safe:animate-spin" size={19}/>Checking the employee manual…</p>}
          </div>)}
        </div>
      </section>
      <form className="mx-auto w-full max-w-3xl px-4 pt-3 pb-4 sm:px-8 sm:pb-6" onSubmit={e=>{e.preventDefault();void send(draft)}}>
        <div className="flex items-end gap-2 rounded-2xl border border-slate-300 p-2.5 shadow-[0_4px_18px_#132d4612] focus-within:border-sea">
          <textarea aria-label="Ask about a policy" ref={input} rows={1} maxLength={1200} value={draft}
            onChange={e=>setDraft(e.target.value)} placeholder="Ask about a policy..."
            onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();void send(draft)}}}
            className="max-h-36 min-w-0 flex-1 resize-none p-2 outline-none focus-visible:outline-none"/>
          <button aria-label="Send question" disabled={busy||loading||!!failure||!draft.trim()} className="rounded-xl bg-sea p-3 text-white hover:bg-teal-800 disabled:bg-[#479790]"><Send size={19}/></button>
        </div>
        <p className="mt-3 text-center text-xs text-slate-500">{busy?'One question at a time. Checking your request…':'Chats are saved locally in PostgreSQL. Follow-ups use the last 4 exchanges in this chat.'}</p>
      </form>
    </main>
  </div>
}

createRoot(document.getElementById('root')!).render(
  <Account>{session=><App key={session.username} {...session}/>}</Account>
)
