import React, { useCallback, useEffect, useRef, useState } from 'react';
import { NavLink, useNavigate } from 'react-router-dom';
import {
  Activity,
  BookOpen,
  FlaskConical,
  History,
  LayoutDashboard,
  LogOut,
  Map as MapIcon,
  Menu,
  PlusCircle,
  Shield,
  Users,
  Waves,
  X,
} from 'lucide-react';
import { useAppContext } from '../context/AppContext';
import { useAuth } from '../context/AuthContext';
import { ModelStatusBadge } from './StatusBadge';

const BASE_NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: LayoutDashboard, end: true },
  { to: '/analysis/new', label: 'New survey', icon: PlusCircle, end: false },
  { to: '/map', label: 'Reef map', icon: MapIcon, end: false },
  { to: '/climate', label: 'Climate', icon: Activity, end: false },
  { to: '/history', label: 'History', icon: History, end: false },
  { to: '/research', label: 'Research & Gates', icon: FlaskConical, end: false },
  { to: '/about', label: 'Methodology', icon: BookOpen, end: false },
];

export function Layout({ children }: { children: React.ReactNode }) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const menuTriggerRef = useRef<HTMLButtonElement | null>(null);
  const { health, regions, selectedRegionId, setSelectedRegionId } = useAppContext();
  const { user, isAdmin, logout } = useAuth();
  const navigate = useNavigate();

  const closeMobileMenu = useCallback((restoreFocus = false) => {
    setMobileMenuOpen(false);
    if (restoreFocus) {
      requestAnimationFrame(() => {
        menuTriggerRef.current?.focus();
      });
    }
  }, []);

  useEffect(() => {
    if (!mobileMenuOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        closeMobileMenu(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileMenuOpen, closeMobileMenu]);

  const navItems = isAdmin
    ? [...BASE_NAV_ITEMS, { to: '/admin/users', label: 'Admin Users', icon: Users, end: false }]
    : BASE_NAV_ITEMS;

  const handleLogout = async () => {
    setMobileMenuOpen(false);
    await logout();
    navigate('/login', { replace: true });
  };

  const sidebarContent = (
    <div className="flex h-full flex-col bg-[var(--rg-sidebar)] text-[var(--rg-sidebar-text)]">
      <div className="flex h-16 items-center justify-between border-b border-white/10 px-4">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[var(--rg-primary)] text-white">
            <Waves className="h-5 w-5" aria-hidden="true" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-white">ReefGuard AI</div>
            <div className="text-xs text-[var(--rg-sidebar-text)]/80">Marine Ops Console</div>
          </div>
        </div>
        <button
          type="button"
          className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-md p-2 text-[var(--rg-sidebar-text)] hover:bg-white/10 lg:hidden"
          onClick={() => closeMobileMenu(true)}
          aria-label="Close navigation menu"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      <nav aria-label="Primary navigation" className="flex-1 space-y-1 px-3 py-4">
        {navItems.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={() => closeMobileMenu(false)}
              className={({ isActive }) =>
                `flex min-h-[40px] items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-[var(--rg-primary-ink)] text-white'
                    : 'text-[var(--rg-sidebar-text)] hover:bg-white/10 hover:text-white'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
              <span>{item.label}</span>
            </NavLink>
          );
        })}
      </nav>

      <div className="border-t border-white/10 p-4 text-xs text-[var(--rg-sidebar-text)]/85">
        <p className="font-medium text-white">Experimental Prototype</p>
        <p className="mt-1 leading-relaxed">
          Hard-coral patch classifier (AGPL-3.0) + NOAA CRW 5 km virtual stations. Not an official
          ecological diagnosis.
        </p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[var(--rg-bg)] text-[var(--rg-text)]">
      <a
        href="#main-content"
        className="no-print sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:inline-flex focus:min-h-[44px] focus:items-center focus:rounded-md focus:bg-[var(--rg-primary-ink)] focus:px-3 focus:py-2 focus:text-sm focus:font-medium focus:text-white"
      >
        Skip to main content
      </a>

      {/* Desktop 224px Sidebar */}
      <aside className="no-print fixed inset-y-0 left-0 z-30 hidden w-56 lg:block">
        {sidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div
          className="no-print fixed inset-0 z-40 flex lg:hidden"
          role="dialog"
          aria-modal="true"
          aria-label="Navigation menu"
        >
          <div
            className="fixed inset-0 bg-slate-900/50"
            onClick={() => closeMobileMenu(true)}
            aria-hidden="true"
          />
          <div className="relative z-50 w-64 max-w-[80vw]">{sidebarContent}</div>
        </div>
      )}

      {/* Main Column */}
      <div className="rg-app-main-shell flex min-h-screen min-w-0 flex-col lg:pl-56">
        <header className="no-print sticky top-0 z-20 border-b border-[var(--rg-border)] bg-[var(--rg-panel)]">
          <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-2.5 px-3 py-2.5 sm:gap-3 sm:px-6 sm:py-3">
            <div className="flex min-w-0 flex-wrap items-center gap-2 sm:gap-3">
              <button
                ref={menuTriggerRef}
                type="button"
                onClick={() => setMobileMenuOpen(true)}
                className="inline-flex min-h-[44px] min-w-[44px] shrink-0 items-center justify-center rounded-md border border-[var(--rg-border)] bg-[var(--rg-panel)] p-2 text-[var(--rg-text)] hover:bg-[var(--rg-bg)] lg:hidden"
                aria-label="Open navigation menu"
                aria-expanded={mobileMenuOpen}
              >
                <Menu className="h-5 w-5" />
              </button>
              <div className="flex min-w-0 flex-wrap items-center gap-1.5 sm:gap-2">
                <span className="text-base font-semibold text-[var(--rg-text)] lg:hidden">
                  ReefGuard AI
                </span>
                <span className="inline-flex items-center rounded-full border border-[var(--rg-border)] bg-[var(--rg-bg)] px-2.5 py-0.5 text-xs font-medium text-[var(--rg-secondary)]">
                  Local prototype
                </span>
                {health && <ModelStatusBadge status={health.model.status} />}
                {health?.db.status === 'unavailable' && (
                  <span className="inline-flex items-center rounded-full border border-red-200 bg-[var(--rg-alert-bg)] px-2.5 py-0.5 text-xs font-medium text-[var(--rg-alert)]">
                    DB unavailable
                  </span>
                )}
              </div>
            </div>

            <div className="flex min-w-0 flex-wrap items-center gap-2.5 sm:gap-3">
              <div className="flex min-w-0 items-center gap-2">
                <label
                  htmlFor="global-region-switcher"
                  className="shrink-0 text-xs font-medium text-[var(--rg-secondary)]"
                >
                  Monitoring region
                </label>
                <select
                  id="global-region-switcher"
                  value={selectedRegionId}
                  onChange={(e) => setSelectedRegionId(e.target.value)}
                  disabled={regions.length === 0}
                  className="min-h-[36px] max-w-[190px] rounded-md border border-[var(--rg-border)] bg-[var(--rg-panel)] px-2.5 py-1.5 text-sm text-[var(--rg-text)] focus:border-[var(--rg-primary-ink)] disabled:opacity-60 sm:max-w-[200px]"
                >
                  {regions.length === 0 ? (
                    <option value="">Loading regions…</option>
                  ) : (
                    regions.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.name}
                      </option>
                    ))
                  )}
                </select>
              </div>

              {user && (
                <div className="flex flex-wrap items-center gap-2 lg:border-l lg:border-[var(--rg-border)] lg:pl-3">
                  <div className="flex items-center gap-1.5 text-xs">
                    <span
                      className="max-w-[150px] truncate font-medium text-[var(--rg-text)]"
                      title={user.email}
                    >
                      {user.fullName || user.email}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 font-mono text-xs font-semibold ${
                        isAdmin
                          ? 'border-[var(--rg-primary)]/30 bg-teal-50 text-[var(--rg-primary-ink)]'
                          : 'border-[var(--rg-border)] bg-[var(--rg-bg)] text-[var(--rg-secondary)]'
                      }`}
                    >
                      {isAdmin && <Shield className="h-3 w-3" aria-hidden="true" />}
                      {user.role}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => void handleLogout()}
                    className="inline-flex min-h-[44px] items-center gap-1 rounded-md border border-[var(--rg-border)] bg-[var(--rg-panel)] px-2.5 py-1 text-xs font-medium text-[var(--rg-text)] hover:bg-[var(--rg-bg)] sm:min-h-[36px]"
                  >
                    <LogOut className="h-3.5 w-3.5" aria-hidden="true" />
                    Logout
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        <main
          id="main-content"
          className="mx-auto w-full min-w-0 max-w-[1400px] flex-1 px-4 py-6 sm:px-6"
        >
          {children}
        </main>
      </div>
    </div>
  );
}
