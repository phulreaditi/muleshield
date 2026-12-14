import { NavLink } from "react-router-dom";

export default function Navbar() {
  return (
    <header className="navbar">
      <div className="navbar-inner">
        <div className="brand">
          <span className="brand-mark">MS</span>
          <div>
            <div className="brand-title">MuleShield</div>
            <div className="brand-subtitle">UPI Mule Detection</div>
          </div>
        </div>
        <nav className="nav-links" aria-label="Main navigation">
          <NavLink to="/" end className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
            Dashboard
          </NavLink>
          <NavLink to="/transactions" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
            Transactions
          </NavLink>
          <NavLink to="/alerts" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
            Alerts
          </NavLink>
          <NavLink to="/model" className={({ isActive }) => (isActive ? "nav-link active" : "nav-link")}>
            Model
          </NavLink>
        </nav>
      </div>
    </header>
  );
}
