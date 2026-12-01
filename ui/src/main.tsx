import { useEffect, useRef, useState } from 'react'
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
type Photo = { url: string; id: string; key: string; file?: File }
const first = photos.find(photo => photo.id.startsWith('0315_')) ?? photos[0]

function App() {
  const [selected, select] = useState<Photo>(first)
  const [status, setStatus] = useState<'Ready' | 'Checking…' | 'Yes' | 'No' | 'Check failed' | 'Preparing…' | 'Preparation failed'>('Ready')
  const gallery = useRef<HTMLDialogElement>(null)
  const [uploads, setUploads] = useState<Photo[]>([])
  const [draft, setDraft] = useState(selected)
  const [error, setError] = useState('')
  const prepared = useRef<Blob | null>(null)
  const urls = useRef(new Set<string>())
  useEffect(() => {
    const active = urls.current
    return () => { for (const url of active) URL.revokeObjectURL(url) }
  }, [])
  useEffect(() => {
    const dialog = gallery.current
    if (!dialog) return
    const observer = new IntersectionObserver(entries => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue
        const image = entry.target as HTMLImageElement
        image.src = image.dataset.src!
        observer.unobserve(image)
      }
    }, { root: dialog })
    // Keep loaded tiles mounted so reopening the dialog reuses their images.
    dialog.querySelectorAll('img[data-src]:not([src])').forEach(image => observer.observe(image))
    return () => observer.disconnect()
  }, [uploads])

  const busy = status === 'Preparing…' || status === 'Checking…'

  function addFile(file?: File) {
    if (!file) return
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type) || file.size > 10 * 1024 * 1024) {
      setError('Choose a JPEG, PNG, or WebP up to 10 MB.')
      return
    }
    const url = URL.createObjectURL(file)
    urls.current.add(url)
    const photo = { id: file.name, key: url, url, file }
    setUploads(items => [photo, ...items])
    setDraft(photo)
    setError('')
    gallery.current?.scrollTo(0, 0)
  }

  async function confirm() {
    gallery.current?.close()
    select(draft)
    prepared.current = null
    if (!draft.file) { setStatus('Ready'); return }
    setStatus('Preparing…')
    try {
      const response = await fetch('/api/prepare', { method: 'POST', body: draft.file })
      if (!response.ok) throw new Error()
      prepared.current = await response.blob()
      setStatus('Ready')
    } catch {
      setStatus('Preparation failed')
    }
  }

  async function check() {
    setStatus('Checking…')
    try {
      const response = await fetch('/api/check', { method: 'POST', body: selected.file ? prepared.current : selected.key })
      if (!response.ok) throw new Error('Prediction failed')
      const { label } = await response.json()
      if (label !== 'my_cat' && label !== 'other_cats') throw new Error('Unknown prediction')
      setStatus(label === 'my_cat' ? 'Yes' : 'No')
    } catch {
      setStatus('Check failed')
    }
  }

  return <>
    <header>
      <a className="brand" href="https://jumaydevs.uz"><img src="/jumay-devs.webp" alt=""/><span>Jumay<b>Devs</b></span></a>
      <span className="product">Cat Index</span>
    </header>
    <main>
      <div className="model-label">ResNet-18 <span> / </span> Binary classifier</div>
      <h1>Same <i>cat?</i></h1>
      <p className="intro">Choose a photo. The classifier predicts whether it shows the reference cat.</p>
      {reference && selected ? <>
        <div className="pair">
          <figure>
            <figcaption>Selected photo <small>{selected.id}</small></figcaption>
            <button className="frame selectable" disabled={busy} aria-label="Choose a cat photo" aria-haspopup="dialog" onClick={() => { setDraft(selected); setError(''); gallery.current?.showModal() }}>
              <img src={selected.url} alt={'Selected cat, photo ' + selected.id}/>
              {status === 'Preparing…' && <span className="preparing"><span className="spinner"/>Preparing photo…</span>}
              <span className="change" hidden={status === 'Preparing…'}><span aria-hidden="true">⊞</span> Change photo</span>
            </button>
          </figure>
          <span className="is" aria-hidden="true">is</span>
          <figure>
            <figcaption>Reference cat <small>{reference.id}</small></figcaption>
            <div className="frame"><img src={reference.url} alt={'Reference cat, photo ' + reference.id}/></div>
          </figure>
        </div>
        <section className="controls" aria-label="Comparison">
          <button className="check" disabled={busy || (Boolean(selected.file) && !prepared.current)} onClick={check}>Check</button>
          <div className="result"><span className="micro">Prediction</span><strong role="status" data-state={status}>{status}</strong></div>
        </section>
        {status === 'Preparation failed' && <p className="note">Choose a JPEG, PNG, or WebP up to 10 MB and 24 megapixels, then select it again.</p>}
        <dialog ref={gallery} aria-labelledby="gallery-title" onClick={e => { if (e.target === gallery.current) gallery.current.close() }}>
          <div className="dialog-inner">
            <div className="dialog-heading"><div><h2 id="gallery-title">Choose a photo</h2><small>{photos.length + uploads.length} photos</small></div>
              <button className="close" aria-label="Close gallery" onClick={() => gallery.current?.close()}>×</button>
            </div>
            <label className="upload" onDragOver={e => e.preventDefault()} onDrop={e => { e.preventDefault(); addFile(e.dataTransfer.files[0]) }}>
              Upload a photo <small>JPEG, PNG or WebP · Up to 10 MB and 24 MP</small>
              <input type="file" accept="image/jpeg,image/png,image/webp" onChange={e => { addFile(e.target.files?.[0]); e.target.value = '' }}/>
            </label>
            {error && <p role="alert">{error}</p>}
            <div className="grid">{[...uploads, ...photos].map(photo =>
              <button key={photo.url} aria-label={'Select photo ' + photo.id} aria-pressed={draft.url === photo.url}
                onClick={() => setDraft(photo)}>
                <img data-src={photo.url} decoding="async" alt=""/><small>{photo.id}</small>
              </button>)}</div>
            <footer><button className="check" onClick={confirm}>Select</button></footer>
          </div>
        </dialog>
      </> : <p>Add cat photos to the dataset to start comparing.</p>}
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<App/>)
