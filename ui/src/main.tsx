import { useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'

const files = import.meta.glob<string>('../../data/{train,val,test}/{my_cat,other_cats}/*.{jpg,JPG,jpeg,JPEG,png,PNG}', {
  eager: true, query: '?url', import: 'default'
})
const photos = Object.entries(files).map(([path, url]) => ({
  url,
  key: path.slice('../../data/'.length),
  id: path.split('/').pop()!.split('.')[0],
  split: path.split('/').at(-3)!,
  target: path.includes('/my_cat/')
})).sort((a, b) => a.id.localeCompare(b.id))
const reference = photos.find(photo => photo.id === '0454_195') ?? photos.find(photo => photo.target && photo.split === 'val')
const first = photos.find(photo => photo.id.startsWith('0315_')) ?? photos[0]

function CatMark() {
  return <svg width="32" height="32" viewBox="0 0 32 32" fill="none" aria-hidden="true">
    <path d="M4 6 12 10Q16 8 20 10L28 6V19C28 30 4 30 4 19Z" fill="currentColor"/>
    <path d="M10 17h2m8 0h2m-7 4 1 1 1-1" stroke="#fbfbef" strokeWidth="2" strokeLinecap="round"/>
  </svg>
}

function App() {
  const [selected, select] = useState(first)
  const [status, setStatus] = useState<'Ready' | 'Checking…' | 'Yes' | 'No' | 'Check failed'>('Ready')
  const gallery = useRef<HTMLDialogElement>(null)
  async function check() {
    setStatus('Checking…')
    try {
      const response = await fetch('/api/check', { method: 'POST', body: selected.key })
      if (!response.ok) throw new Error('Prediction failed')
      const { label } = await response.json()
      if (label !== 'my_cat' && label !== 'other_cats') throw new Error('Unknown prediction')
      setStatus(label === 'my_cat' ? 'Yes' : 'No')
    } catch {
      setStatus('Check failed')
    }
  }

  return <>
    <header><div className="brand"><CatMark/> Cat Index</div><span className="micro">Photo comparison</span></header>
    <main>
      <h1>Same <i>cat?</i></h1>
      <p className="intro">Choose a photo and compare it with the reference cat.</p>
      {reference && selected ? <>
        <div className="pair">
          <figure>
            <figcaption>Selected photo</figcaption>
            <button className="frame selectable" disabled={status === 'Checking…'} aria-label="Choose a cat photo" aria-haspopup="dialog" onClick={() => gallery.current?.showModal()}>
              <img src={selected.url} alt={'Selected cat, photo ' + selected.id}/>
              <span className="change"><span aria-hidden="true">⊞</span> Change photo</span>
            </button>
            <small>{selected.id}</small>
          </figure>
          <span className="is">is</span>
          <figure>
            <figcaption>Reference cat</figcaption>
            <div className="frame"><img src={reference.url} alt={'Reference cat, photo ' + reference.id}/></div>
            <small>{reference.id}</small>
          </figure>
        </div>
        <section className="controls" aria-label="Comparison">
          <button className="check" disabled={status === 'Checking…'} onClick={check}>Check</button>
          <div className="result"><span className="micro">Status</span><strong role="status" data-state={status}>{status}</strong></div>
        </section>
        <dialog ref={gallery} aria-labelledby="gallery-title" onClick={e => { if (e.target === gallery.current) gallery.current.close() }}>
          <div className="dialog-inner">
            <div className="dialog-heading"><div><h2 id="gallery-title">Choose a photo</h2><small>{photos.length} photos</small></div>
              <button className="close" aria-label="Close gallery" onClick={() => gallery.current?.close()}>×</button>
            </div>
            <div className="grid">{photos.map(photo =>
              <button key={photo.url} aria-label={'Select photo ' + photo.id} aria-pressed={selected.url === photo.url}
                onClick={() => { select(photo); setStatus('Ready'); gallery.current?.close() }}>
                <img src={photo.url} loading="lazy" alt=""/><small>{photo.id}</small>
              </button>)}</div>
          </div>
        </dialog>
      </> : <p>Add cat photos to the dataset to start comparing.</p>}
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
