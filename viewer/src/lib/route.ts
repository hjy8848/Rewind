import { useCallback, useEffect, useState } from 'react';
import type { TabId } from '../types';

/** Everything that identifies "what you are looking at". Lives in the URL hash so any view can be
 *  shared as a link and survives a refresh. */
export interface Route {
  run: string;
  tab: TabId;
  task: string;
  trace: string;
  /** Second run for the comparison tab. */
  vs: string;
}

const TABS: TabId[] = ['overview', 'calibration', 'files', 'trace', 'evolution', 'compare'];

function parse(hash: string): Route {
  const q = new URLSearchParams(hash.replace(/^#\/?/, ''));
  const tab = q.get('tab') as TabId | null;
  return {
    run: q.get('run') ?? '',
    tab: tab && TABS.includes(tab) ? tab : 'overview',
    task: q.get('task') ?? '',
    trace: q.get('trace') ?? '',
    vs: q.get('vs') ?? '',
  };
}

function serialize(route: Route): string {
  const q = new URLSearchParams();
  (Object.keys(route) as (keyof Route)[]).forEach((key) => {
    if (route[key] && !(key === 'tab' && route[key] === 'overview')) q.set(key, route[key]);
  });
  const s = q.toString();
  return s ? `#/${s}` : '#/';
}

export function useRoute(): [Route, (patch: Partial<Route>, replace?: boolean) => void] {
  const [route, setRoute] = useState<Route>(() => parse(window.location.hash));

  useEffect(() => {
    const onChange = () => setRoute(parse(window.location.hash));
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);

  const update = useCallback((patch: Partial<Route>, replace = false) => {
    const next = { ...parse(window.location.hash), ...patch };
    const hash = serialize(next);
    if (hash === window.location.hash || (hash === '#/' && !window.location.hash)) return;
    if (replace) {
      window.history.replaceState(null, '', hash);
      setRoute(next);
    } else {
      window.location.hash = hash;
    }
  }, []);

  return [route, update];
}
