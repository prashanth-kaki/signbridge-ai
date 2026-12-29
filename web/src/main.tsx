import { StrictMode, useState, useEffect, type FormEvent } from 'react';
import { createRoot } from 'react-dom/client';
import {
  ArrowRight,
  Hand,
  Eye,
  EyeOff,
  SlidersHorizontal,
  LogOut,
  X,
  ShieldCheck,
  Languages,
  Mail,
  LockKeyhole,
} from 'lucide-react';
import { api, errorKey } from './api';
import { strings, defaults, type Settings, type Message } from './strings';
import { Camera } from './Camera';
import './styles.css';

type Profile = { settings: Settings; email: string };
function App() {
  const [settings, setSettings] = useState(defaults);
  const [open, setOpen] = useState(false);
  const [signed, setSigned] = useState(false);
  const [pending, setPending] = useState(true);
  const [register, setRegister] = useState(false);
  const [show, setShow] = useState(false);
  const [message, setMessage] = useState<Message>();
  const t = strings[settings.language];
  function report(key: Message) {
    if (key === 'expired') setSigned(false);
    setMessage(key);
  }
  useEffect(() => {
    const ctrl = new AbortController();
    api<Profile>('me', 'GET', undefined, ctrl.signal)
      .then((p) => {
        if (!ctrl.signal.aborted) {
          setSettings(p.settings);
          setSigned(true);
        }
      })
      .catch((e) => {
        if (!ctrl.signal.aborted && errorKey(e) !== 'expired')
          report(errorKey(e));
      })
      .finally(() => {
        if (!ctrl.signal.aborted) setPending(false);
      });
    return () => ctrl.abort();
  }, []);
  useEffect(() => {
    document.documentElement.lang = settings.language;
  }, [settings.language]);
  async function change(next: Settings) {
    setSettings(next);
    if (signed) {
      try {
        await api('settings', 'PUT', next);
      } catch (e) {
        setSettings(settings);
        report(errorKey(e));
      }
    }
  }
  async function enter(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const fields = new FormData(e.currentTarget);
    setPending(true);
    setMessage(undefined);
    try {
      await api(
        register ? 'auth/register' : 'auth/login',
        'POST',
        Object.fromEntries(fields),
      );
      if (register) await api('settings', 'PUT', settings);
      const profile = await api<Profile>('me');
      setSettings(profile.settings);
      setSigned(true);
      setShow(false);
      setOpen(false);
    } catch (err) {
      report(errorKey(err));
    } finally {
      setPending(false);
    }
  }
  async function exit(remove = false) {
    if (remove && !window.confirm(t.confirmDelete)) return;
    setMessage(undefined);
    setOpen(false);
    setRegister(false);
    setSigned(false);
    setPending(true);
    try {
      await api(remove ? 'me' : 'auth/logout', remove ? 'DELETE' : 'POST');
    } catch (e) {
      report(errorKey(e));
      setSigned(errorKey(e) !== 'expired');
    } finally {
      setPending(false);
    }
  }
  return (
    <div
      className={
        'app ' + settings.textSize + (settings.highContrast ? ' contrast' : '')
      }
      onKeyDown={(e) => {
        if (e.key === 'Escape') setOpen(false);
      }}
    >
      <header>
        <div className="bar">
          <div className="brand">
            <span>
              <Hand size={24} />
            </span>
            SignBridge <b>AI</b>
          </div>
          <button
            className="link"
            onClick={() =>
              change({
                ...settings,
                language: settings.language === 'en' ? 'te' : 'en',
              })
            }
          >
            <Languages />
            {settings.language === 'en' ? 'తెలుగు' : 'English'}
          </button>
          <button
            className="secondary icon"
            title={t.settings}
            aria-label={t.settings}
            aria-expanded={open}
            onClick={() => setOpen(!open)}
          >
            <SlidersHorizontal />
          </button>
          {signed && (
            <button className="link" onClick={() => exit()}>
              <LogOut />
              {t.logout}
            </button>
          )}
          {open && (
            <div className="preferences card">
              <h2>
                {t.settings}
                <button
                  className="link"
                  aria-label={t.close}
                  onClick={() => setOpen(false)}
                >
                  <X />
                </button>
              </h2>
              <label>
                <input
                  type="checkbox"
                  checked={settings.textSize === 'large'}
                  onChange={(e) =>
                    change({
                      ...settings,
                      textSize: e.target.checked ? 'large' : 'normal',
                    })
                  }
                />
                {t.large}
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={settings.highContrast}
                  onChange={(e) =>
                    change({ ...settings, highContrast: e.target.checked })
                  }
                />
                {t.contrast}
              </label>
              {signed && (
                <button className="link danger" onClick={() => exit(true)}>
                  {t.remove}
                </button>
              )}
            </div>
          )}
        </div>
      </header>
      {message && (
        <div className="alert" role="alert">
          {t[message]}
          <button
            aria-label={t.dismiss}
            className="link"
            onClick={() => setMessage(undefined)}
          >
            <X />
          </button>
        </div>
      )}
      {signed ? (
        <Camera t={t} report={report} />
      ) : (
        <main className="auth card">
          <aside>
            <span className="tag">
              <span />
              {t.tag}
            </span>
            <div className="art" aria-hidden="true">
              <div className="orbit" />
              <div className="orbit two" />
              <div className="print">
                <Hand size={118} strokeWidth={1.35} />
              </div>
              <div className="spark">✦</div>
              <div className="spark mini">✦</div>
              <div className="wave">
                {[12, 23, 36, 19, 30, 51, 34, 21, 12].map((h, i) => (
                  <i key={i} style={{ height: h }} />
                ))}
              </div>
            </div>
            <h2>{t.pitch}</h2>
            <p>{t.intro}</p>
          </aside>
          <form onSubmit={enter}>
            <h1>{register ? t.join : t.welcome}</h1>
            <p>{register ? t.joinSub : t.subtitle}</p>
            <label htmlFor="email">{t.email}</label>
            <div className="field">
              <Mail />
              <input
                id="email"
                name="email"
                required
                type="email"
                autoComplete="email"
                maxLength={254}
              />
            </div>
            <label htmlFor="password">{t.password}</label>
            <div className="field">
              <LockKeyhole />
              <input
                id="password"
                name="password"
                required
                minLength={10}
                maxLength={128}
                type={show ? 'text' : 'password'}
                autoComplete={register ? 'new-password' : 'current-password'}
              />
              <button
                className="link"
                type="button"
                aria-label={t.password}
                aria-pressed={show}
                onClick={() => setShow(!show)}
              >
                {show ? <EyeOff /> : <Eye />}
              </button>
            </div>
            {register && <small>{t.hint}</small>}
            <button className="primary" type="submit" disabled={pending}>
              {pending ? t.saving : register ? t.register : t.signIn}
              <ArrowRight />
            </button>
            <div className="switch">
              {register ? t.existing : t.newUser}{' '}
              <button
                type="button"
                disabled={pending}
                className="link"
                onClick={() => {
                  setRegister(!register);
                  setMessage(undefined);
                }}
              >
                {register ? t.signIn : t.register}
              </button>
            </div>
            <div className="tip">
              <ShieldCheck />
              {t.privacy}
            </div>
          </form>
        </main>
      )}
    </div>
  );
}
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
