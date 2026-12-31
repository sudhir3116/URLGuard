import { useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  BarChart3,
  Clock,
  LogOut,
  Menu,
  Radar,
  ScanSearch,
  ShieldCheck,
  X,
} from 'lucide-react';
import { useAuth } from '../context/AuthContext';
import { useScans } from '../context/ScanContext';

const NAV_ITEMS = [
  { to: '/dashboard', label: 'Command', icon: Radar },
  { to: '/analysis', label: 'URL Analysis', icon: ScanSearch },
  { to: '/analytics', label: 'Threat Analytics', icon: BarChart3 },
  { to: '/history', label: 'Scan History', icon: Clock, showCount: true },
  { to: '/reliability', label: 'Reliability', icon: Activity },
];

export default function AppShell() {
  const { user, logout } = useAuth();
  const { totalScans } = useScans();
  const [mobileOpen, setMobileOpen] = useState(false);

  const initials = (user?.name || 'U')
    .split(' ')
    .map((p) => p[0])
    .join('')
    .slice(0, 2)
    .toUpperCase();

  return (
    <div className="shell-layout">
      <aside className={`sidebar-rail ${mobileOpen ? 'mobile-open' : ''}`}>
        <div className="rail-brand">
          <div className="brand-orb">
            <ShieldCheck size={20} />
          </div>
          <div>
            <h1>URLGuard ML</h1>
            <span>Threat Intel</span>
          </div>
          {mobileOpen && (
            <button
              type="button"
              className="btn btn-secondary"
              style={{ marginLeft: 'auto', padding: '0.35rem' }}
              onClick={() => setMobileOpen(false)}
              aria-label="Close navigation"
            >
              <X size={16} />
            </button>
          )}
        </div>

        <nav className="rail-nav" aria-label="Primary modules">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `rail-link ${isActive ? 'active' : ''}`
                }
              >
                {({ isActive }) => (
                  <>
                    {isActive && (
                      <motion.span
                        layoutId="nav-active-pill"
                        className="rail-active-pill"
                        transition={{ type: 'spring', stiffness: 380, damping: 32 }}
                      />
                    )}
                    <span className="rail-link-content">
                      <Icon size={18} />
                      <span>{item.label}</span>
                      {item.showCount && (
                        <span className="rail-badge">{totalScans}</span>
                      )}
                    </span>
                  </>
                )}
              </NavLink>
            );
          })}
        </nav>

        <div className="rail-footer">
          <div className="analyst-card">
            <div className="analyst-avatar">{initials}</div>
            <div className="analyst-meta">
              <div className="analyst-name">{user?.name}</div>
              <div className="analyst-email">{user?.email}</div>
            </div>
          </div>
          <button
            type="button"
            className="btn btn-secondary btn-block"
            onClick={logout}
          >
            <LogOut size={16} />
            Logout
          </button>
        </div>
      </aside>

      <div className="shell-main">
        <header className="mobile-topbar">
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
            <div className="brand-orb" style={{ width: 32, height: 32 }}>
              <ShieldCheck size={16} />
            </div>
            <strong>URLGuard ML</strong>
          </div>
          <button
            type="button"
            className="btn btn-secondary"
            style={{ padding: '0.45rem 0.65rem' }}
            onClick={() => setMobileOpen((v) => !v)}
            aria-label="Open navigation"
          >
            <Menu size={18} />
          </button>
        </header>

        <div className="module-viewport">
          <Outlet />
        </div>
      </div>
    </div>
  );
}
