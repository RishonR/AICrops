using System;
using System.Linq;
using System.Reflection;

internal static class InspectTradingHours
{
    private static void Main()
    {
        Assembly assembly = Assembly.LoadFrom(@"C:\Program Files\NinjaTrader 8\bin\NinjaTrader.Core.dll");
        Type type = assembly.GetType("NinjaTrader.Data.TradingHours", true);
        foreach (PropertyInfo property in type.GetProperties(BindingFlags.Public | BindingFlags.Static))
            Console.WriteLine("PROPERTY " + property.PropertyType.FullName + " " + property.Name);
        foreach (MethodInfo method in type.GetMethods(BindingFlags.Public | BindingFlags.Static).Where(value => !value.IsSpecialName))
            Console.WriteLine("METHOD " + method);
    }
}
