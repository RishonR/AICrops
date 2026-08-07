using System;
using System.Reflection;

internal static class InspectBarsRequest
{
    private static void Main()
    {
        Assembly assembly = Assembly.LoadFrom(@"C:\Program Files\NinjaTrader 8\bin\NinjaTrader.Core.dll");
        Type type = assembly.GetType("NinjaTrader.Data.BarsRequest", true);
        foreach (ConstructorInfo constructor in type.GetConstructors(BindingFlags.Public | BindingFlags.Instance))
            Console.WriteLine("CTOR " + constructor);
    }
}
