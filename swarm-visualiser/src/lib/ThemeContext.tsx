"use client";
import { createContext, useContext } from "react";
import { getTokens, Tokens } from "./tokens";

export const ThemeContext = createContext<Tokens>(getTokens("dark"));
export const useTokens = () => useContext(ThemeContext);
